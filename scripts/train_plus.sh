#!/usr/bin/env bash
# V3.4+ on a server with one 96 GB GPU (RTX PRO 6000 Blackwell): from the download to the comparison with GenCast.
#
#   nohup bash scripts/train_plus.sh >> plus.log 2>&1 &
#
# Every step continues where it was interrupted. After a stop, start the same command again.
# With the argument --rehearse it ends before the training, and has printed how long that would take.
# The ensemble has NETWORKS networks, trained one after another. They share the training without noise.
# The first one is complete and scored by itself before the second one starts.
# The settings below can be given in front of the command, for example DATA=/nvme/era15 bash scripts/train_plus.sh
set -euo pipefail
cd "$(dirname "$0")/.."

CONFIG=${CONFIG:-configs/v34plus.json}
DATA=${DATA:-data/era15}  # Needs 470 GB of fast disk.
GRID=${GRID:-data/grid15.npz}
OUT=${OUT:-runs/plus}
NETWORKS=${NETWORKS:-4}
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
    python -m aerofno.v3.train --config "$CONFIG" --data "$DATA" --device "$DEVICE" --readers "$READERS" "$@"
}
score() {  # score NUMBER-OF-NETWORKS MODEL...
    local card=$OUT/scorecard_$1.npz
    shift
    # shellcheck disable=SC2086
    [ -e "$card" ] || python -m aerofno.v3.evaluate --model "$@" --data "$DATA" --device "$DEVICE" --out "$card" \
        --leads $LEADS $SCORED
}

mkdir -p "$OUT"
exec 9> "$OUT/lock"
if ! flock -n 9; then
    echo "This script is at work in $OUT already. Start it again when that run has ended" >&2
    exit 1
fi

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
if [ ! -e "$OUT/run.json" ]; then
    python -m pytest tests -k each_device -q
fi

say "2/6 ERA5 and the geography"
python scripts/atlas_era.py --out "$DATA" --start "$START" --stop "$STOP" --columns "$LONGITUDES" --workers "$WORKERS"
[ -e examples/quarter/static.npz ] || python scripts/quarter_static.py --out examples/quarter
[ -e examples/quarter/regions.npz ] || python scripts/wide_regions.py --out examples/quarter/regions.npz
[ -e "$GRID" ] || python -m aerofno.v3.data --data "$DATA" --source examples/quarter --out "$GRID"

say "3/6 Forecasts of the dynamical core for the training period"
python -m aerofno.v3.dynamics --config "$CONFIG" --data "$DATA" --grid "$GRID" --device "$DEVICE" --batch 32

if [ ! -e "$OUT/run.json" ]; then
    say "4/6 Rehearsal: time and memory of every stage"
    train --grid "$GRID" --out "$OUT" --rehearse 10
fi
if [ "${1:-}" = --rehearse ]; then
    say "Ready to train. Start the same command without --rehearse"
    exit
fi

models=()
runs=()
for n in $(seq "$NETWORKS"); do
    if [ "$n" = 1 ]; then
        folder=$OUT
        start=(--grid "$GRID")
    else
        folder=$OUT/network$n
        start=(--network "$n" --base "$OUT/pretrained.pt")
    fi
    if [ ! -e "$folder/model.pt" ]; then
        say "5/6 Training, network $n of $NETWORKS"
        train "${start[@]}" --out "$folder" --resume
        # These serve to continue an interrupted run only. They take three times the room of model.pt.
        rm -f "$folder/start.pt" "$folder/state.pt" "$folder/selected.pt" "$folder/latest.pt"
    fi
    models+=("$folder/model.pt")
    if [ "$n" = 1 ] || [ "$n" = "$NETWORKS" ]; then
        say "6/6 Scores on 2020 with $n of $NETWORKS networks, against GenCast"
        score "$n" "${models[@]}"
        runs+=("V3.4+ ($n)=$OUT/scorecard_$n.npz")
        python scripts/bench_table.py --reference "$REFERENCE" --runs "${runs[@]}"
    fi
done
say "Done"
