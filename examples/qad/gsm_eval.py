"""GSM8K test accuracy of a running llama-server (OpenAI chat API), thinking off, greedy."""
import json
import re
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

port, n, out = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
think = len(sys.argv) > 4 and sys.argv[4] == "think"
rows = [json.loads(l) for l in open("runs/data/gsm8k_test.jsonl")][:n]


def gold(a):
    return a.split("####")[-1].strip().replace(",", "")


def pred(text):
    text = text.split("</think>")[-1]
    m = re.findall(r"\\boxed\{([^{}]*)\}", text)
    s = m[-1] if m else text
    nums = re.findall(r"-?\d[\d,]*\.?\d*", s)
    return nums[-1].replace(",", "").rstrip(".") if nums else None


def same(p, g):
    try:
        return p is not None and abs(float(p) - float(g)) < 1e-6
    except ValueError:
        return False


def ask(r):
    body = {
        "messages": [{"role": "user", "content": r["question"] + "\nPlease reason step by step, and put your final answer within \\boxed{}."}],
        "max_tokens": 6144 if think else 1536,
        "chat_template_kwargs": {"enable_thinking": think},
    }
    # greedy decoding loops in thinking mode; use the model's recommended thinking sampler there
    body.update({"temperature": 0.6, "top_p": 0.95, "top_k": 20, "seed": 1} if think else {"temperature": 0.0})
    req = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    for _ in range(3):
        try:
            res = json.load(urllib.request.urlopen(req, timeout=1800))
            msg = res["choices"][0]["message"]
            text = (msg.get("reasoning_content") or "") + "</think>" + (msg.get("content") or "")
            return {"q": r["question"], "gold": gold(r["answer"]), "pred": pred(text), "tokens": res["usage"]["completion_tokens"],
                    "finish": res["choices"][0]["finish_reason"], "tail": text[-600:]}
        except Exception as e:  # noqa: BLE001
            err = str(e)
            time.sleep(2)
    return {"q": r["question"], "gold": gold(r["answer"]), "pred": None, "tokens": 0, "finish": "error: " + err}


t0 = time.time()
with ThreadPoolExecutor(8) as ex:
    res = list(ex.map(ask, rows))
ok = sum(same(x["pred"], x["gold"]) for x in res)
with open(out, "w") as f:
    for x in res:
        f.write(json.dumps(x) + "\n")
toks = sum(x["tokens"] for x in res)
cut = sum(x["finish"] == "length" for x in res)
errs = sum(x["finish"].startswith("error") for x in res)
print(f"GSM8K {ok}/{len(res)} = {100*ok/len(res):.2f}%  tokens {toks} ({toks/len(res):.0f}/q), cut {cut}, errors {errs}, {time.time()-t0:.0f}s", flush=True)
