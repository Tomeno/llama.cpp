"""packed token sequences for distillation: a mix of web text, chat and math, rendered with the Qwen chat template."""
import os
import json
import random
import sys

import numpy as np
import pyarrow.parquet as pq
from transformers import AutoTokenizer

L = 2048
N_TRAIN, N_VAL = int(sys.argv[1]), int(sys.argv[2])
OUT = sys.argv[3]
tok = AutoTokenizer.from_pretrained(os.environ.get("QAD_HF_DIR", "runs/qad/hf"))
EOT = tok.convert_tokens_to_ids("<|endoftext|>")
rng = random.Random(1234)
D = "runs/data/chat/"


def chat(msgs):
    msgs = [{"role": m["role"], "content": m["content"]} for m in msgs if m.get("content")]
    if len(msgs) < 2 or msgs[-1]["role"] != "assistant":
        return None
    return tok.apply_chat_template(msgs, tokenize=False)


def src_fineweb():
    t = pq.ParquetFile("runs/qad/data/fineweb/sample/10BT/001_00000.parquet")
    for rg in range(t.num_row_groups):
        for x in t.read_row_group(rg, columns=["text"]).column("text").to_pylist():
            yield x + "<|endoftext|>"


def src_parquet(f, conv):
    t = pq.ParquetFile(f)
    for rg in range(t.num_row_groups):
        for r in t.read_row_group(rg).to_pylist():
            s = conv(r)
            if s:
                yield s


def wildchat(r):
    if r["language"] != "English" or r["toxic"] or r["redacted"]:
        return None
    return chat(r["conversation"][:4])


def oasst_trees():
    # first reply chain of every English tree: prompt -> best ranked assistant reply
    t = pq.read_table(D + "oasst2/data/train-00000-of-00001-88ba0162028a73fc.parquet").to_pylist()
    by_parent = {}
    for r in t:
        by_parent.setdefault(r["parent_id"], []).append(r)
    for r in by_parent.get(None, []):
        if r["lang"] != "en":
            continue
        msgs = [{"role": "user", "content": r["text"]}]
        cur = r
        while True:
            kids = [k for k in by_parent.get(cur["message_id"], []) if not k["deleted"]]
            if not kids:
                break
            cur = min(kids, key=lambda k: k["rank"] if k["rank"] is not None else 99)
            msgs.append({"role": "assistant" if cur["role"] == "assistant" else "user", "content": cur["text"]})
        if len(msgs) > 1 and msgs[-1]["role"] != "assistant":
            msgs = msgs[:-1]
        s = chat(msgs)
        if s:
            yield s


def src_math():
    rows = []
    for f in sorted(__import__("glob").glob("runs/data/math_*_train.jsonl")):
        for line in open(f):
            r = json.loads(line)
            rows.append(chat([{"role": "user", "content": r["problem"]}, {"role": "assistant", "content": r["solution"]}]))
    for line in open("runs/data/gsm8k_train.jsonl"):
        r = json.loads(line)
        a = r["answer"].replace("####", "The answer is")
        rows.append(chat([{"role": "user", "content": r["question"]}, {"role": "assistant", "content": a}]))
    rng.shuffle(rows)
    yield from rows


SOURCES = {  # name: (generator, share of tokens)
    "fineweb": (src_fineweb(), 0.35),
    "ultrachat": (src_parquet(D + "ultrachat_200k/data/train_sft-00000-of-00003-a3ecf92756993583.parquet", lambda r: chat(r["messages"])), 0.15),
    "magpie": (src_parquet(D + "smoltalk/data/smol-magpie-ultra/train-00000-of-00006.parquet", lambda r: chat(r["messages"])), 0.15),
    "wildchat": (src_parquet(D + "WildChat-1M/data/train-00000-of-00014.parquet", wildchat), 0.05),
    "oasst": (oasst_trees(), 0.05),
    "math": (src_math(), 0.25),
}


def pack(n_seq, label):
    need = {k: int(v[1] * n_seq * L) for k, v in SOURCES.items()}
    docs, got = [], {}
    for k, (gen, _) in SOURCES.items():
        n = 0
        while n < need[k]:
            d = tok(next(gen))["input_ids"][:L]
            docs.append(d)
            n += len(d)
        got[k] = n
    rng.shuffle(docs)
    flat = [t for d in docs for t in d][: n_seq * L]
    arr = np.array(flat, dtype=np.int32).reshape(-1, L)
    print(label, arr.shape, got, flush=True)
    return arr


# documents already used by an earlier build (same order): consume and drop them
for n_skip in map(int, sys.argv[4:]):
    pack(n_skip, "skipped")
# val first: its documents are taken from the streams first, so train never sees them
val = pack(N_VAL, "val")
train = pack(N_TRAIN, "train")
np.save(OUT + "_val.npy", val)
np.save(OUT + "_train.npy", train)
