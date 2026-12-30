#!/bin/sh
# llama.cpp evals of GGUF files: KL vs BF16 on wikitext-2 test, then GSM8K (thinking off)
# usage: eval_ll.sh TAG=path.gguf [TAG=path.gguf ...]
# env: QAD_BF16 (reference GGUF), QAD_TEXT (KL text), QAD_KLD (output dir), NGSM (GSM8K questions, 0: skip)
D=$(cd "$(dirname "$0")" && pwd)
R=$(cd "$D/../.." && pwd)
cd $R
B=$R/build/bin
K=${QAD_KLD:-$R/runs/qad/kld}
mkdir -p $K
BASE=$K/wt_base.kld
NGSM=${NGSM:-400}
if [ ! -f $BASE ]; then
    $B/llama-perplexity -m ${QAD_BF16:-runs/qad/Qwen3.5-4B-BF16.gguf} -f ${QAD_TEXT:-runs/qad/data/wikitext-2-raw/wiki.test.raw} -c 2048 --chunks 16 \
        -ngl 99 --kl-divergence-base $BASE > $K/base.log 2>&1 || { echo "BASE FAILED"; exit 1; }
    echo "base logits saved"
fi
for tm in "$@"; do
    tag=${tm%%=*}; m=${tm#*=}
    $B/llama-perplexity -m $m -ngl 99 -c 2048 --kl-divergence-base $BASE --kl-divergence > $K/$tag.log 2>&1 || { echo "$tag KLD FAILED"; continue; }
    echo "$tag: $(grep -E '^Mean +KLD' $K/$tag.log) | $(grep -E '^Same top p' $K/$tag.log)"
    [ "$NGSM" -gt 0 ] || continue
    $B/llama-server -m $m -ngl 99 -np 8 -c 16384 --port 8091 > $K/$tag.server.log 2>&1 &
    pid=$!
    end=$(( $(date +%s) + 300 ))
    until curl -sf http://127.0.0.1:8091/health > /dev/null; do
        if [ $(date +%s) -gt $end ] || ! kill -0 $pid 2>/dev/null; then echo "$tag server failed"; break; fi
        sleep 2
    done
    timeout 3600 .venv/bin/python $D/gsm_eval.py 8091 $NGSM $K/$tag.gsm.jsonl | sed "s/^/$tag /"
    kill $pid; wait $pid 2>/dev/null
done
echo "EVAL DONE"
