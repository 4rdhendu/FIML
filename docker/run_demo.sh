#!/bin/bash
# Meta-train few-shot models on CIFAR-FS with the repository's train.py and meta-test them
# (5-way 1-shot and 5-shot) with test.py. Variants (space-separated in VARIANTS):
#   fiml          FIML: ResNet-12, dense features + fusion, transductive entropy term (learned weight)
#   fiml_notrans  the same base learner without the transductive term (entropy weight fixed to 0)
#   protonet      ProtoNet head on the same ResNet-12 backbone (MetaOptNet-style baseline)
# Defaults are a short smoke test; the replication used EPOCHS=12 BATCHES=250.
#   EPOCHS          meta-training epochs (paper/README: 60)
#   BATCHES         batches of 16 episodes per epoch (code default 1000)
#   VAL_EPISODES    validation episodes per epoch (code default 2000)
#   TEST_EPISODES   test episodes (paper: 1000)
#   ENTROPY_WEIGHT  initial transductive weight for "fiml" (code default 1e3 collapses, see log)
#   OUT_DIR         output directory (default: a new temporary directory)
set -euo pipefail
EPOCHS="${EPOCHS:-6}"
BATCHES="${BATCHES:-30}"
VAL_EPISODES="${VAL_EPISODES:-100}"
TEST_EPISODES="${TEST_EPISODES:-200}"
VARIANTS="${VARIANTS:-fiml}"
ENTROPY_WEIGHT="${ENTROPY_WEIGHT:-10}"
OUT_DIR="${OUT_DIR:-$(mktemp -d)}"
export FIML_BATCHES_PER_EPOCH="$BATCHES"
cd /opt/fiml
test -f "$FIML_CIFAR_FS_DIR/CIFAR_FS_train.pickle" || { echo "[demo] missing CIFAR-FS pickles in $FIML_CIFAR_FS_DIR"; echo "[demo] RESULT: FAIL"; exit 1; }
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true

summary="$OUT_DIR/summary.txt"
: > "$summary"
common=(--network ResNet_DC --dataset CIFAR_FS)
for v in $VARIANTS; do
    case "$v" in
        fiml) args=(--head FIML --norm-feat 1 --entropy-weight "$ENTROPY_WEIGHT") ;;
        fiml_notrans) args=(--head FIML --norm-feat 1 --entropy-weight 0 --learn-entropy-weights False) ;;
        protonet) args=(--head ProtoNet --algorithm-type Other --DC-support False --DC-query-inner False) ;;
        *) echo "[demo] unknown variant $v"; exit 1 ;;
    esac
    train_extra=(); test_extra=(--steepest-descent-iter 5)
    if [ "$v" = protonet ]; then
        train_extra=(--train-query-loss 0 --val-fusion-module 0); test_extra=(--test-fusion-module 0)
    fi
    start=$(date +%s)
    python train.py --save-path "$OUT_DIR/$v" --tensorboard-dir "$OUT_DIR/$v/tb" "${common[@]}" "${args[@]}" \
        "${train_extra[@]}" --train-shot 15 --eps 0.1 --learn-rate 0.1 --val-shot 5 \
        --num-epoch "$EPOCHS" --val-episode "$VAL_EPISODES"
    echo "[demo] $v meta-training wall time: $(( $(date +%s) - start )) s" | tee -a "$summary"
    for shot in 1 5; do
        log="$OUT_DIR/test_${v}_${shot}shot.txt"
        start=$(date +%s)
        python test.py --load "$OUT_DIR/$v/best_model.pth" --episode "$TEST_EPISODES" --way 5 --shot "$shot" \
            --query 15 "${common[@]}" "${args[@]}" "${test_extra[@]}" 2>&1 | tee "$log"
        acc="$(grep -E "^Episode \[" "$log" | tail -1 | sed -E 's/.*Accuracy: ([0-9.]+ ± [0-9.]+) %.*/\1/')"
        echo "[demo] $v 5-way ${shot}-shot test accuracy: $acc % ($TEST_EPISODES episodes, $(( $(date +%s) - start )) s)" | tee -a "$summary"
    done
done

cat "$summary"
# Pass if every evaluated model is clearly above the 20 % chance level of a 5-way task.
if awk '{for(i=1;i<=NF;i++) if($i=="accuracy:") { if ($(i+1)+0 <= 25) bad=1; n++ }} END {exit (bad || n==0)}' "$summary"; then
    echo "[demo] RESULT: PASS"
else
    echo "[demo] RESULT: FAIL"
    exit 1
fi
