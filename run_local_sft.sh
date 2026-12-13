#!/usr/bin/env bash
set -euo pipefail
cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
export PYTHONPATH="$PWD/src"
export TOKENIZERS_PARALLELISM=false
export USE_TF=0 USE_FLAX=0
PYTHON_BIN=${PYTHON_BIN:-python}
RUN_DIR=${RUN_DIR:-work/local-sft}
mkdir -p "$RUN_DIR"

"$PYTHON_BIN" -m esteropt.cli generate --out "$RUN_DIR/synthetic.csv" --tasks 12 --seed 42
"$PYTHON_BIN" -m esteropt.local_sft train --data "$RUN_DIR/synthetic.csv" --out "$RUN_DIR/adapter" "$@"
for MODEL in base sft; do
    adapter=()
    if [[ $MODEL == sft ]]; then
        adapter=(--adapter "$RUN_DIR/adapter")
    fi
    "$PYTHON_BIN" -m esteropt.local_sft predict --data "$RUN_DIR/synthetic.csv" \
        --out "$RUN_DIR/$MODEL.csv" --batch-size 32 --threads 2 "$@" ${adapter[@]+"${adapter[@]}"}
done
"$PYTHON_BIN" -m esteropt.cli calibrate --data "$RUN_DIR/synthetic.csv" \
    --predictions "$RUN_DIR/sft.csv" --out "$RUN_DIR/calibration.json"
"$PYTHON_BIN" -m esteropt.cli benchmark --config configs/demo.json --data "$RUN_DIR/synthetic.csv" \
    --pretrained "$RUN_DIR/base.csv" --sft "$RUN_DIR/sft.csv" \
    --calibration "$RUN_DIR/calibration.json" --out "$RUN_DIR/benchmark"
"$PYTHON_BIN" analyze_primary.py "$RUN_DIR/benchmark/runs.csv" > "$RUN_DIR/primary.json"
"$PYTHON_BIN" analyze_predictions.py "$RUN_DIR/synthetic.csv" "$RUN_DIR/base.csv" "$RUN_DIR/sft.csv" > "$RUN_DIR/prediction_metrics.json"
