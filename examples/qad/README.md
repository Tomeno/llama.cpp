# QAD: train the scales of an existing GGUF

Distill an existing low-bit GGUF against its BF16 model. Only the fp16 block scales (`d`, `dmin`) and the F32 tensors (norms, SSM `a`, `dt` bias) are trained. The integer codes, tensor types and file size stay the same, so the output is a normal GGUF.

The model is rebuilt in PyTorch from the GGUF codes (`qgguf.py` decomposes each block as `d*U + dmin*M`). The loss is KL on the top-32 teacher log-probs plus one "rest" bucket. The teacher log-probs are cached first. Supported now: Qwen3.5 dense (`model.py` maps GGUF names to HF, including the V-head reorder of the linear-attention layers).

```sh
export QAD_HF_DIR=path/to/Qwen3.5-4B            # HF BF16 teacher + tokenizer
python examples/qad/build_data.py 2048 48 data/mix1
python examples/qad/teacher.py data/mix1_train.npy data/mix1_train_t 32 2
python examples/qad/teacher.py data/mix1_val.npy   data/mix1_val_t   32 2
python examples/qad/train.py --gguf in.gguf --data data/mix1 --steps 256 --eval-every 32 --out out.gguf
QAD_BF16=bf16.gguf QAD_TEXT=wiki.test.raw examples/qad/eval_ll.sh out=out.gguf   # KL vs BF16 + GSM8K
```

`check_map.py` and `check_sub.py` check that the decomposition and the GGUF write-back are exact.

Qwen3.5-4B, ISTA-DASLab GSQ Q2_K_XL as the start point, RTX A4000 16 GB (about 980 tok/s, 10.6 GiB):

| model | KL vs BF16, wikitext-2 (16 x 2048) | same top-1 | GSM8K 400, no thinking |
|---|---|---|---|
| Q8_0 | 0.0015 | 98.4% | 92.25% |
| GSQ Q2_K_XL | 0.1389 | 83.8% | 88.75% |
| + scales, 1 epoch (4.2M tok) | 0.1197 | 85.0% | 89.75% |
| + scales, 2 epochs (8.4M tok) | 0.1161 | 85.2% | 90.25% |
| Unsloth UD-Q2_K_XL | 0.2143 | 79.9% | 84.00% |

The GSM8K differences between GSQ and the trained files are not significant (McNemar p = 0.3-0.5). The block scales give about 93% of the KL gain, the F32 tensors about 7%.

What did not work:

- Training the 4-bit Q2_K / Q3_K sub-block scales (`--sub`, straight-through rounding): KL gets worse once integer steps start.
- Flipping single 2-bit codes from straight-through gradients: held-out KL got worse in every variant tried.
