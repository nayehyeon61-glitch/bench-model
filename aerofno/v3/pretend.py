"""A graphics processor that is only pretended, for machines that have none.

Python code sees tensors on cuda:0. Any operation that mixes them with tensors
of the host raises an error, as on a real one. With hold='cpu' their numbers
lie in ordinary memory and every operation is computed there. So the whole
training can run on the pretended device, and must give the numbers of the
processor bit for bit: the tests use it to check that everything is moved
that has to be. With hold='meta' the tensors have shapes but no numbers.
Nothing is computed, but the memory that would be in use is counted
(aerofno.v3.budget).

Where TF32 is allowed (`torch.backends.cuda.matmul.allow_tf32`), the factors
of float32 matrix products are rounded to its 10 bits, as on Ampere and newer
GPUs. It says nothing about the speed of a real device.
"""
from contextlib import contextmanager
from unittest import mock
import weakref

import numpy as np
import torch
from torch.nn import functional as F
from torch.utils._python_dispatch import TorchDispatchMode
from torch.utils._pytree import tree_flatten, tree_map
from torch.utils.flop_counter import flop_registry

GPU = torch.device('cuda', 0)
BLOCK = 512  # bytes, the unit in which the allocator of PyTorch hands out memory
PRODUCTS = {f'aten::{name}' for name in ('mm', 'bmm', 'addmm', 'baddbmm', 'mv', 'addmv')}


class Meter:
    """Memory of the tensors on the pretended device, in use now and at the most, in bytes. And the operations.

    `work` counts the multiplications and additions of matrix products and
    convolutions, forward and backward.
    """

    def __init__(self):
        self.live = self.peak = self.work = 0
        self.known = {}

    def see(self, tensor):
        storage = tensor.untyped_storage()
        key, size = storage._cdata, -(-storage.nbytes() // BLOCK) * BLOCK
        if key in self.known:
            return
        self.known[key] = weakref.ref(storage, lambda _: self.forget(key, size))
        self.live += size
        self.peak = max(self.peak, self.live)

    def forget(self, key, size):
        self.live -= size
        del self.known[key]

    def reset(self):
        self.peak, self.work = self.live, 0


def _listed(index):
    """An index with its lists as tensors of the host.

    PyTorch makes the tensor itself for a real device. For one without data it
    would leave out the numbers.
    """
    if isinstance(index, tuple):
        return tuple(torch.as_tensor(v) if isinstance(v, (list, np.ndarray)) else v for v in index)
    return torch.as_tensor(index) if isinstance(index, (list, np.ndarray)) else index


def _rounded(x):
    """A float32 tensor with 10 bits of mantissa in place of 23. Others as they are."""
    if not isinstance(x, torch.Tensor) or x.dtype not in (torch.float32, torch.complex64):
        return x
    if x.is_complex():
        return torch.view_as_complex(_rounded(torch.view_as_real(x.resolve_conj())))
    return ((x.contiguous().view(torch.int32) + (1 << 12)) & -(1 << 13)).view(torch.float32)


def _halved(func):
    """A product with the casts of an autocast region. The C++ side does not take our tensors for those of a GPU."""
    def product(*args, **kwargs):
        if torch.is_autocast_enabled('cuda'):
            half = torch.get_autocast_dtype('cuda')
            args, kwargs = tree_map(lambda x: x.to(half) if isinstance(x, Away) and x.dtype == torch.float32 else x,
                                    (args, kwargs))
        return func(*args, **kwargs)
    return product


class Away(torch.Tensor):
    """A tensor on the pretended device. `held` has the numbers, or only the shape."""

    @staticmethod
    def __new__(cls, held, place):
        # For the C++ side it is a tensor without data, for which autograd needs no driver of a real device.
        return torch.Tensor._make_wrapper_subclass(cls, held.size(), strides=held.stride(), device='meta',
                                                   storage_offset=held.storage_offset(), dtype=held.dtype,
                                                   layout=held.layout)

    def __init__(self, held, place):
        self.held, self.place = held, place
        if place.meter is not None:
            place.meter.see(held)

    device = property(lambda self: GPU)
    is_cuda = property(lambda self: True)
    is_meta = property(lambda self: False)

    def __getitem__(self, index):
        return super().__getitem__(_listed(index))

    def __setitem__(self, index, value):
        super().__setitem__(_listed(index), value)

    __matmul__ = _halved(torch.Tensor.__matmul__)
    __rmatmul__ = _halved(torch.Tensor.__rmatmul__)

    def __reduce_ex__(self, protocol):
        # In a file it is an ordinary tensor. A real one is moved to the host when the file is read.
        return self.held.detach().__reduce_ex__(protocol)

    def tolist(self):
        return self.held.tolist()

    def new_tensor(self, data, **options):
        return torch.tensor(data, **{'dtype': self.dtype, **options}).to(GPU)

    def __repr__(self):
        return f'Away({self.held!r})'

    @classmethod
    def __torch_dispatch__(cls, func, types, args=(), kwargs=None):
        place = next(x.place for x in tree_flatten((args, kwargs))[0] if isinstance(x, Away))
        return place.compute(func, args, kwargs or {})


class Place(TorchDispatchMode):
    """Everything that happens while the device is pretended passes through `compute`."""

    def __init__(self, hold='cpu', meter=None):
        super().__init__()
        self.hold, self.meter = torch.device(hold), meter

    def __torch_dispatch__(self, func, types, args=(), kwargs=None):
        return self.compute(func, args, kwargs or {})

    def compute(self, func, args, kwargs):
        name, returns = func._schema.name, func._schema.returns
        given = [x for x in tree_flatten((args, kwargs))[0] if isinstance(x, torch.Tensor)]
        away = any(isinstance(x, Away) for x in given)
        # Like a real device, take single numbers and indices of the host, but no other arrays.
        mixed = [x for x in given if x.ndim and not isinstance(x, Away)]
        if name in ('aten::index', 'aten::index_put', 'aten::index_put_') and isinstance(args[0], Away):
            mixed = [x for x in mixed if x.is_floating_point()]
        if away and mixed and name not in ('aten::_to_copy', 'aten::copy_'):
            raise RuntimeError(f'{name}: some tensors are on the host and some on the device')
        if self.hold.type == 'meta' and away and name in ('aten::_local_scalar_dense', 'aten::equal'):
            # Without numbers every question has the answer yes, and every value is one.
            kind = given[0].dtype
            return True if name == 'aten::equal' or kind == torch.bool else 1. if kind.is_floating_point else 1
        if kwargs.get('device') is not None:
            away = torch.device(kwargs['device']).type != 'cpu'
            kwargs = dict(kwargs, device=self.hold if away else torch.device('cpu'))
        bare = [tree_map(lambda x: x.held if isinstance(x, Away) else x, v) for v in (args, kwargs)]
        if self.hold.type == 'meta' and name == 'aten::copy_' and any(isinstance(x, Away) for x in given):
            # A shape has no numbers to give or take.
            return args[0]
        if away and name in PRODUCTS and self.hold.type == 'cpu' and torch.backends.cuda.matmul.allow_tf32:
            bare[0] = tree_map(_rounded, bare[0])
        out = func(*bare[0], **bare[1])
        if self.meter is not None and func._overloadpacket in flop_registry:
            self.meter.work += flop_registry[func._overloadpacket](*bare[0], **bare[1], out_val=out)
        if not returns:
            return None
        if 'out' in kwargs:
            return kwargs['out']
        if name.endswith('_') and given:
            return args[0]
        # PyTorch marks a complex conjugate and computes it later. The C++ side does not see the mark.
        return tree_map(lambda x: Away(x.resolve_conj().resolve_neg(), self)
                        if away and isinstance(x, torch.Tensor) else x, out)


@contextmanager
def pretended_gpu(hold='cpu', meter=None):
    """Inside this context torch behaves as if there were one CUDA device. Name it 'cuda:0'."""
    tensor, generator = torch.tensor, torch.Generator

    def make(data, **options):
        device = torch.device(options.pop('device', None) or 'cpu')
        return tensor(data, **options).to(device)

    overwrite = torch.__future__.get_overwrite_module_params_on_conversion()
    torch.__future__.set_overwrite_module_params_on_conversion(True)
    fakes = dict(is_available=lambda: True, _lazy_init=lambda: None, get_device_name=lambda *_: 'pretended',
                 is_bf16_supported=lambda *_, **__: True, is_current_stream_capturing=lambda: False,
                 empty_cache=lambda: None, synchronize=lambda *_: None,
                 max_memory_allocated=lambda *_: meter.peak if meter else 0, max_memory_reserved=lambda *_: 0,
                 reset_peak_memory_stats=lambda *_: meter.reset() if meter else None)
    products = {n: _halved(getattr(torch, n)) for n in ('matmul', 'bmm', 'baddbmm', 'einsum')}
    layers = {n: _halved(getattr(F, n)) for n in ('linear', 'conv2d', 'scaled_dot_product_attention')}
    try:
        with mock.patch.multiple(torch.cuda, **fakes), mock.patch.multiple(torch, tensor=make, **products), \
                mock.patch.multiple(F, **layers), \
                mock.patch.object(torch, 'Generator', lambda device='cpu': generator()), \
                mock.patch.object(torch.Tensor, 'pin_memory', lambda self, *_: self), Place(hold, meter) as place:
            yield place
    finally:
        torch.__future__.set_overwrite_module_params_on_conversion(overwrite)
