#!/usr/bin/env python3
"""Generate retrieval prompts for llama-lod-gen (JSONL: id, prompt, answer, task, length, depth).

Haystacks are natural text (e.g. wikitext-2 train) from random offsets, so every prompt is
different and nothing is repetitive filler. Lengths are approximate (chars per token estimate).

Tasks:
  passkey   one 5-digit pass key at a given depth, asked at the end
  multikey  N needles "One of the special magic numbers for <word> is: <7 digits>." at random
            depths; one of them is asked (RULER niah_multikey style)
  vartrack  a chain of variable assignments VAR X = 12345, VAR Y = VAR X, ... spread through the
            text; asks for every variable that holds the value (RULER variable tracking style,
            scored on the first variable name of the chain's last hop)
"""

import argparse
import json
import random
import re

WORDS = ("apple river castle violet thunder marble garden falcon copper lantern meadow "
         "harbor pepper silver canyon orchid glacier ember willow saffron beacon cobalt").split()


def load_text(paths):
    text = ""
    for p in paths:
        with open(p, encoding="utf-8", errors="replace") as f:
            text += f.read()
    # drop wikitext heading markers and collapse blank runs
    text = re.sub(r"\n\s*\n+", "\n\n", text)
    return text


def haystack(text, rng, n_chars):
    start = rng.randrange(0, len(text) - n_chars - 1)
    # start at a paragraph boundary
    nl = text.find("\n\n", start)
    if nl != -1 and nl < start + 5000:
        start = nl + 2
    return text[start:start + n_chars]


def insert_at(hay, depth, needle):
    pos = int(len(hay) * depth)
    # insert at a sentence boundary
    dot = hay.find(". ", pos)
    if dot != -1 and dot < pos + 2000:
        pos = dot + 2
    return hay[:pos] + needle + " " + hay[pos:]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--text", nargs="+", required=True)
    ap.add_argument("--lengths", default="16384,32768")
    ap.add_argument("--tasks", default="passkey,multikey")
    ap.add_argument("--n", type=int, default=10, help="samples per (task, length)")
    ap.add_argument("--chars-per-token", type=float, default=4.5)
    ap.add_argument("--n-keys", type=int, default=4)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--chat", default="raw", choices=["raw", "chatml-nothink"],
                    help="raw completion, or a ChatML user turn with the answer prefix in the assistant turn "
                         "(thinking disabled with an empty think block)")
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    rng = random.Random(args.seed)
    text = load_text(args.text)
    intro = "Below is a long text. Somewhere in it there is important information. Read it and answer the question at the end.\n\n"

    with open(args.out, "w") as f:
        for length in [int(x) for x in args.lengths.split(",")]:
            n_chars = int((length - 120) * args.chars_per_token)
            for task in args.tasks.split(","):
                for i in range(args.n):
                    depth = (i + 0.5) / args.n  # spread over the context
                    hay = haystack(text, rng, n_chars)
                    if task == "passkey":
                        key = str(rng.randrange(10000, 99999))
                        needle = f"The pass key is {key}. Remember it. {key} is the pass key."
                        body = insert_at(hay, depth, needle)
                        question, prefix = "What is the pass key?", "The pass key is"
                        answer = key
                    elif task == "multikey":
                        words = rng.sample(WORDS, args.n_keys)
                        nums = [str(rng.randrange(1000000, 9999999)) for _ in words]
                        depths = sorted(rng.random() * 0.95 + 0.025 for _ in words)
                        target = rng.randrange(len(words))
                        depths[target] = depth  # the asked key sits at the controlled depth
                        body = hay
                        for w, num, d in sorted(zip(words, nums, depths), key=lambda x: -x[2]):
                            body = insert_at(body, d, f"One of the special magic numbers for {w} is: {num}.")
                        question = f"What is the special magic number for {words[target]} mentioned in the text?"
                        prefix = f"The special magic number for {words[target]} is:"
                        answer = nums[target]
                    elif task == "vartrack":
                        names = ["".join(rng.choice("ABCDEFGHIJKLMNOPQRSTUVWXYZ") for _ in range(5)) for _ in range(4)]
                        val = str(rng.randrange(10000, 99999))
                        stmts = [f"VAR {names[0]} = {val}."] + [f"VAR {names[j]} = VAR {names[j-1]}." for j in range(1, 4)]
                        depths = sorted(rng.random() * 0.9 + 0.05 for _ in stmts)
                        depths[0] = min(depth, depths[1] - 0.01) if depth < depths[1] else depths[0]
                        body = hay
                        for s, d in sorted(zip(stmts, depths), key=lambda x: -x[1]):
                            body = insert_at(body, d, s)
                        question = (f"Which value does VAR {names[3]} hold, following the chain of assignments in the text? "
                                    f"Answer with the number.")
                        prefix = f"VAR {names[3]} holds the value"
                        answer = val
                    else:
                        raise SystemExit(f"unknown task {task}")
                    if args.chat == "raw":
                        prompt = intro + body + "\n\n" + question + " " + prefix
                    else:
                        prompt = ("<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n" + intro +
                                  body + "\n\n" + question + "<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n\n" + prefix)
                    rec = {"id": f"{task}-{length}-{i}", "task": task, "length": length,
                           "depth": round(depth, 3), "prompt": prompt, "answer": answer}
                    f.write(json.dumps(rec) + "\n")


if __name__ == "__main__":
    main()
