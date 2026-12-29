#!/usr/bin/env bash
# V3.4+ on a server with one 96 GB GPU (RTX PRO 6000 Blackwell): from the download to the comparison with GenCast.
#
#   nohup bash scripts/train_plus.sh >> plus.log 2>&1 &
#
# Every step continues where it was interrupted. After a stop, start the same command again.
# With the argument --rehearse it ends before the training, and has printed how long that would take.
# The settings below can be given in front of the command, for example DATA=/nvme/era15 bash scripts/train_plus.sh
set -euo pipefail
cd "$(dirname "$0")/.."

CONFIG=${CONFIG:-configs/v34plus.json}
DATA=${DATA:-data/era15}  # Needs 500 GB of fast disk.
GRID=${GRID:-data/grid15.npz}
OUT=${OUT:-runs/plus}
DEVICE=${DEVICE:-cuda}
START=${START:-1987-01-01}
STOP=${STOP:-2021-01-16T12}
LONGITUDES=${LONGITUDES:-240}
WORKERS=${WORKERS:-16}  # Threads that download.
READERS=${READERS:-4}  # Threads that read the data of the next updates.
SCORED=${SCORED:---start 2020-01-01T00 --stop 2021-01-01T00 --stride 44 --block 4 --members 50 --member-batch 25}
LEADS=${LEADS:-12 24 48 72 120 168 240 360}
REFERENCE=${REFERENCE:-reference/gencast_2020_240x121.npz}

say() { echo; echo "== $(date '+%F %T') $*"; }
train() {
    python -m aerofno.v3.train --config "$CONFIG" --data "$DATA" --grid "$GRID" --device "$DEVICE" \
        --readers "$READERS" --out "$OUT" "$@"
}

say "1/6 The device"
python - "$DEVICE" <<'PY'
import sys
import torch

device = torch.device(sys.argv[1])
print("PyTorch", torch.__version__, "built for CUDA", torch.version.cuda)
if device.type == "cuda":
    if not torch.cuda.is_available():
        sys.exit("PyTorch finds no GPU. Install its build for CUDA 12.8 or newer and a driver that supports it")
    gpu = torch.cuda.get_device_properties(device)
    print(f"{gpu.name}, {gpu.total_memory / 2**30:.0f} GiB")
    # A build that is too old for the GPU has no kernels for it. This product then fails.
    x = torch.randn(256, 256, device=device, dtype=torch.bfloat16)
    print("bf16 product", tuple((x @ x).shape))
PY
if [ ! -e "$OUT/start.pt" ]; then
    python -m pytest tests -k each_device -q
fi

say "2/6 ERA5 and the geography"
python scripts/atlas_era.py --out "$DATA" --start "$START" --stop "$STOP" --columns "$LONGITUDES" --workers "$WORKERS"
[ -e examples/quarter/static.npz ] || python scripts/quarter_static.py --out examples/quarter
[ -e examples/quarter/regions.npz ] || python scripts/wide_regions.py --out examples/quarter/regions.npz
[ -e "$GRID" ] || python -m aerofno.v3.data --data "$DATA" --source examples/quarter --out "$GRID"

say "3/6 Forecasts of the dynamical core for the training period"
python -m aerofno.v3.dynamics --config "$CONFIG" --data "$DATA" --grid "$GRID" --device "$DEVICE" --batch 32

if [ ! -e "$OUT/start.pt" ]; then
    say "4/6 Rehearsal: time and memory of every stage"
    train --rehearse 10
fi
if [ "${1:-}" = --rehearse ]; then
    exit
fi

say "5/6 Training"
train --resume

say "6/6 Scores on 2020, against GenCast"
# shellcheck disable=SC2086
[ -e "$OUT/scorecard.npz" ] || python -m aerofno.v3.evaluate --model "$OUT/model.pt" --data "$DATA" --device "$DEVICE" \
    --out "$OUT/scorecard.npz" --leads $LEADS $SCORED
python scripts/bench_table.py --reference "$REFERENCE" --runs "V3.4+=$OUT/scorecard.npz"
say "Done"
