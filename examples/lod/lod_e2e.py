#!/usr/bin/env python3
"""End-to-end training through LoD attention (PyTorch prototype, Qwen3.5 HF checkpoint).

The model runs with a custom attention function in its full-attention layers: queries before the last
--q-last positions use dense attention, the last --q-last queries use LoD (regions from the keys before
them, as the replay tool builds them; routing with the base settings and the group union). Region
assignment and routing are discrete and use detached keys; region sums, exact keys and summaries are
differentiable, so gradients reach every archived key and every query.

Loss: KL(dense teacher || LoD student) over the next-token distributions of the last --q-last positions.
The teacher is the same model with dense attention and no adapters.

Trainable parts (any combination):
  --lora R     LoRA of rank R on q_proj, k_proj, v_proj of the full-attention layers
  --summary    per layer and kv head: per-dim variance weight gvec and ln(n) weight lnw of closed regions
  --metric     assign keys to regions by cosine of A k, A = M^(1/2), M = E[q q^T] from teacher queries (fixed)
"""

from __future__ import annotations

import argparse
import math
import sys
import time
from pathlib import Path

import torch
import torch.nn.functional as F
from torch.utils.checkpoint import checkpoint

sys.path.insert(0, str(Path(__file__).parent))
import lod_replay as R  # noqa: E402
from lod_adapt import replay_params  # noqa: E402
from lod_route import representatives  # noqa: E402

from transformers import AutoConfig, AutoTokenizer, Qwen3_5ForCausalLM  # noqa: E402
from transformers.modeling_utils import AttentionInterface  # noqa: E402
from transformers.integrations.sdpa_attention import sdpa_attention_forward  # noqa: E402


class Ctx:
    mode = "dense"          # dense | lod
    q_last = 2048
    P = None
    args = None
    summ = {}               # layer -> (gvec [nkv, d], lnw [nkv])
    metric = {}             # layer -> A [nkv, d, d]
    qstat = None            # layer -> accumulated q q^T, when collecting
    stats = {}
    poskl = None            # per-position KL, when collecting


def lod_heads(q, K, V, layer, s):
    """q [Qn, H, d] (last Qn queries), K/V [T, nkv, d] (all positions). Returns [Qn, H, dv]."""
    a, P = Ctx.args, Ctx.P
    T, nkv, d = K.shape
    Qn, H, _ = q.shape
    g = H // nkv
    with torch.no_grad():
        Kd = K.detach().float()
        use_m = layer in Ctx.metric and (a.metric_layers is None or layer in a.metric_layers)
        Kb = torch.einsum("tkd,ked->tke", Kd, Ctx.metric[layer]) if use_m else Kd
        heads, cov, _, _, _ = R.build(P, Kb, V.detach().float(), T)
    t = torch.arange(T, device=K.device)
    pos = T - Qn + torch.arange(Qn, device=K.device)
    causal = t[None] <= pos[:, None]
    out = []
    for kvh in range(nkv):
        h = heads[kvh]
        own = h.owner[1:cov + 1]
        Kf, Vf = K[:, kvh].float(), V[:, kvh].float()
        k, v = Kf[1:cov + 1], Vf[1:cov + 1]
        cnt = torch.zeros(h.R, device=K.device).index_add_(0, own, torch.ones(cov, device=K.device))
        c1 = cnt.clamp_min(1)
        mean = torch.zeros(h.R, d, device=K.device).index_add(0, own, k) / c1[:, None]
        var = (torch.zeros(h.R, d, device=K.device).index_add(0, own, k * k) / c1[:, None] - mean * mean).clamp_min(0)
        vmean = torch.zeros(h.R, v.shape[1], device=K.device).index_add(0, own, v) / c1[:, None]
        qg = q[:, kvh * g:(kvh + 1) * g].float()                         # [Qn, G, d]
        if layer in Ctx.summ:
            gvec, lnw = Ctx.summ[layer][0][kvh], Ctx.summ[layer][1][kvh]
        else:
            gvec, lnw = torch.full((d,), P.summary_gamma, device=K.device), torch.ones((), device=K.device)
        with torch.no_grad():
            md, vd, qd = mean.detach(), var.detach(), qg.detach()
            dd = s * torch.einsum("bgd,rd->bgr", qd, md)
            corr = 0.5 * s * s * P.summary_gamma * torch.einsum("bgd,rd->bgr", qd * qd, vd)
            corr = torch.where(cnt[None, None] > 1, corr, torch.zeros_like(corr))
            route = dd + c1.log()[None, None] + corr + torch.log(corr.clamp_min(0) + P.rank_err)
            if a.reps:
                # a region also opens when one of its members farthest from the mean matches the query
                rep = representatives(own, k.detach(), md, h.R, a.reps)
                rl = s * torch.einsum("bgd,rnd->bgrn", qd, k.detach()[rep.clamp_min(0)]).masked_fill((rep < 0)[None, None], -torch.inf)
                rr = torch.maximum(route, rl.amax(-1))
                if a.rerank:
                    # only the best rerank * route_count regions by the base score are checked
                    cand = route.masked_fill((cnt < 0.5)[None, None], -torch.inf).topk(min(a.rerank * P.route_count, h.R), -1).indices
                    rr = torch.full_like(rr, -torch.inf).scatter_(2, cand, rr.gather(2, cand))
                route = rr
            route = route.masked_fill((cnt < 0.5)[None, None], -torch.inf)
            if a.open_all:
                opened = (cnt > 0.5)[None].expand(Qn, -1).clone()
            else:
                top = route.topk(min(P.route_count, h.R), -1).indices
                op = torch.zeros(Qn, g, h.R, dtype=torch.bool, device=K.device).scatter_(2, top, True)
                opened = (op & (cnt <= P.max_region_size)[None, None]).any(1)
            arch = torch.zeros(T, dtype=torch.bool, device=K.device)
            arch[1:cov + 1] = True
            ownfull = torch.zeros(T, dtype=torch.long, device=K.device)
            ownfull[1:cov + 1] = own
            Ctx.stats.setdefault("opened", []).append(float(opened.sum(1).float().mean()))

        def block(qb, opb, cb, Kf, Vf, mean, var, vmean, gvec, lnw):
            ex = cb & (~arch[None] | opb.gather(1, ownfull[None].expand(qb.shape[0], -1)))
            lg = (s * torch.einsum("bgd,td->bgt", qb, Kf)).masked_fill(~ex[:, None], -torch.inf)
            cr = 0.5 * s * s * torch.einsum("bgd,rd->bgr", qb * qb, var * gvec[None])
            cr = torch.where(cnt[None, None] > 1, cr, torch.zeros_like(cr))
            L = s * torch.einsum("bgd,rd->bgr", qb, mean) + lnw * c1.log()[None, None] + cr
            closed = ~opb & (cnt > 0.5)[None]
            L = L.masked_fill(~closed[:, None], -torch.inf)
            m = torch.maximum(lg.amax(-1), L.amax(-1)).detach()
            we, wc = (lg - m[..., None]).exp(), (L - m[..., None]).exp()
            return (we @ Vf + wc @ vmean) / (we.sum(-1) + wc.sum(-1))[..., None]

        ob = []
        for b0 in range(0, Qn, a.qblock):
            sl = slice(b0, b0 + a.qblock)
            ob.append(checkpoint(block, qg[sl], opened[sl], causal[sl], Kf, Vf, mean, var, vmean, gvec, lnw, use_reentrant=False))
            if a.attn_err:
                with torch.no_grad():
                    lgd = (s * torch.einsum("bgd,td->bgt", qg[sl], Kf)).masked_fill(~causal[sl][:, None], -torch.inf)
                    ref = torch.softmax(lgd, -1) @ Vf
                    e = (ob[-1] - ref).norm(dim=-1) / ref.norm(dim=-1).clamp_min(1e-12)
                    Ctx.stats.setdefault(("err", layer), []).append(e.flatten())
        out.append(torch.cat(ob))
    return torch.cat(out, 1)                                               # [Qn, H, dv]


def attn_fn(module, query, key, value, attention_mask, scaling=None, dropout=0.0, **kw):
    # query [1, H, T, d], key/value [1, nkv, T, d]
    T = query.shape[2]
    if Ctx.qstat is not None:
        H, nkv = query.shape[1], key.shape[1]
        qq = query[0, :, -Ctx.q_last:].float().reshape(nkv, H // nkv, -1, query.shape[-1])
        m = torch.einsum("kgtd,kgte->kde", qq, qq)
        prev = Ctx.qstat.get(module.layer_idx)
        Ctx.qstat[module.layer_idx] = (m if prev is None else prev[0] + m, (prev[1] if prev else 0) + qq.shape[1] * qq.shape[2])
    if Ctx.mode == "dense" or T <= Ctx.q_last + 2048:
        return sdpa_attention_forward(module, query, key, value, attention_mask, scaling=scaling, dropout=dropout, **kw)
    n0 = T - Ctx.q_last
    o0, _ = sdpa_attention_forward(module, query[:, :, :n0], key[:, :, :n0], value[:, :, :n0], None, scaling=scaling, dropout=dropout, **kw)
    o1 = lod_heads(query[0, :, n0:].transpose(0, 1), key[0].transpose(0, 1), value[0].transpose(0, 1), module.layer_idx, scaling)
    return torch.cat([o0, o1.to(o0.dtype)[None]], 1), None


class LoRA(torch.nn.Module):
    def __init__(self, base: torch.nn.Linear, r: int, alpha: float):
        super().__init__()
        self.base, self.r, self.scale = base, r, alpha / r
        self.A = torch.nn.Parameter(torch.randn(r, base.in_features, device=base.weight.device) / math.sqrt(base.in_features))
        self.B = torch.nn.Parameter(torch.zeros(base.out_features, r, device=base.weight.device))
        self.on = True

    def forward(self, x):
        y = self.base(x)
        if self.on:
            y = y + ((x.float() @ self.A.T) @ self.B.T * self.scale).to(y.dtype)
        return y


def kl_last(model, ids, teacher_lp, a):
    """Student hidden states with LoD, then KL(teacher || student) over the last q_last positions in chunks."""
    hs = model.model(input_ids=ids).last_hidden_state[0, -a.q_last:]
    tot = 0.0
    n = hs.shape[0]
    tv, ti = teacher_lp
    for c0 in range(0, n, 256):
        lp = F.log_softmax(model.lm_head(hs[c0:c0 + 256]).float(), -1)
        tl = tv[c0:c0 + 256].to(lp.device).float()                  # teacher top-k log-probs
        sl = lp.gather(1, ti[c0:c0 + 256].to(lp.device).long())
        pt = tl.exp()
        # top-k terms plus the rest of the mass as one bucket
        rt = (1 - pt.sum(-1)).clamp_min(1e-8)
        rs = (1 - sl.exp().sum(-1)).clamp_min(1e-8)
        kp = (pt * (tl - sl)).sum(-1) + rt * (rt.log() - rs.log())
        if Ctx.poskl is not None:
            Ctx.poskl.append(kp.detach().cpu())
        tot = tot + kp.sum()
    return tot / n


def teacher_topk(hs, model, k):
    vs, is_ = [], []
    for c in range(0, hs.shape[0], 256):
        lp = F.log_softmax(model.lm_head(hs[c:c + 256]).float(), -1)
        v, i = lp.topk(k, -1)
        vs.append(v.cpu())
        is_.append(i.to(torch.int32).cpu())
    return torch.cat(vs), torch.cat(is_)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="models/hf/Qwen3.5-0.8B")
    ap.add_argument("--train", nargs="+", required=True, help="text files")
    ap.add_argument("--eval", nargs="+", required=True)
    ap.add_argument("--max-tok", type=int, default=49152)
    ap.add_argument("--q-last", type=int, default=2048)
    ap.add_argument("--qblock", type=int, default=128)
    ap.add_argument("--gamma", type=float, default=0.75)
    ap.add_argument("--route-count", type=int, default=16)
    ap.add_argument("--ubatch", type=int, default=2048)
    ap.add_argument("--topk", type=int, default=64, help="teacher tokens kept per position (rest: one bucket)")
    ap.add_argument("--open-all", action="store_true", help="open every region (must equal dense)")
    ap.add_argument("--lora", type=int, default=0)
    ap.add_argument("--lora-alpha", type=float, default=16.0)
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--metric", action="store_true")
    ap.add_argument("--metric-layers", help="comma list: apply the metric only to these layers")
    ap.add_argument("--reps", type=int, default=0, help="route also by N representative members per region")
    ap.add_argument("--rerank", type=int, default=0, help="with --reps: check only the best rerank * route_count regions")
    ap.add_argument("--pos-kl", action="store_true", help="report how the KL is spread over positions")
    ap.add_argument("--attn-err", action="store_true", help="also report the per-layer attention error against dense")
    ap.add_argument("--summary-init", help="lod_adapt.py --out file to start the summary weights from")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--slr", type=float, default=3e-3, help="lr of the summary weights")
    ap.add_argument("--out")
    a = ap.parse_args()
    a.ubatch = a.q_last
    a.metric_layers = [int(x) for x in a.metric_layers.split(",")] if a.metric_layers else None
    torch.backends.cuda.matmul.allow_tf32 = True
    dev = "cuda"
    Ctx.args, Ctx.q_last = a, a.q_last
    Ctx.P = replay_params(a)
    AttentionInterface.register("lod", attn_fn)
    cfg = AutoConfig.from_pretrained(a.model).text_config
    model = Qwen3_5ForCausalLM.from_pretrained(a.model, config=cfg, dtype=torch.bfloat16).to(dev)
    model.config._attn_implementation = "lod"
    for p in model.parameters():
        p.requires_grad_(False)
    tok = AutoTokenizer.from_pretrained(a.model)
    att_layers = [i for i, t in enumerate(cfg.layer_types) if t == "full_attention"]
    nkv, hd = cfg.num_key_value_heads, cfg.head_dim

    def load(paths):
        out = []
        for pth in paths:
            ids = tok(open(pth).read(), return_tensors="pt").input_ids[:, :a.max_tok]
            ids = ids[:, :ids.shape[1] // a.q_last * a.q_last]
            out.append(ids.to(dev))
        return out

    tr, ev = load(a.train), load(a.eval)
    print(f"train tokens {[x.shape[1] for x in tr]} eval tokens {[x.shape[1] for x in ev]}", flush=True)

    # teacher: dense, no adapters; also collects query statistics for the metric
    t0 = time.time()
    Ctx.mode = "dense"
    Ctx.qstat = {} if a.metric else None
    teach = []
    with torch.no_grad():
        for ids in tr + ev:
            hs = model.model(input_ids=ids).last_hidden_state[0, -a.q_last:]
            teach.append(teacher_topk(hs, model, a.topk))
    if a.metric:
        # train chats only for calibration: recompute stats on train set
        Ctx.qstat = {}
        with torch.no_grad():
            for ids in tr:
                model.model(input_ids=ids)
        for il, (m, n) in Ctx.qstat.items():
            ev_, evec = torch.linalg.eigh((m / n).double())
            ev_ = ev_.clamp_min(ev_.amax(-1, keepdim=True) * 1e-4).sqrt()
            Ctx.metric[il] = (evec * ev_[:, None, :] @ evec.transpose(1, 2)).float()
        Ctx.qstat = None
    t_tr, t_ev = teach[:len(tr)], teach[len(tr):]
    print(f"teacher done in {time.time() - t0:.0f} s", flush=True)

    params = []
    loras = []
    if a.lora:
        for il in att_layers:
            at = model.model.layers[il].self_attn
            for name in ("q_proj", "k_proj", "v_proj"):
                lo = LoRA(getattr(at, name), a.lora, a.lora_alpha)
                setattr(at, name, lo)
                loras.append(lo)
                params += [lo.A, lo.B]
    sparams = []
    if a.summary:
        for il in att_layers:
            gv = torch.full((nkv, hd), a.gamma, device=dev)
            lw = torch.ones(nkv, device=dev)
            if a.summary_init:
                # start from statically trained weights (lod_adapt.py --out), keyed "layer.kvh"
                st = torch.load(a.summary_init)["summary"]
                for k in range(nkv):
                    gv[k] = st[f"{il}.{k}"]["gvec"].to(dev)
                    lw[k] = st[f"{il}.{k}"]["lnw"].to(dev)
            gv, lw = torch.nn.Parameter(gv), torch.nn.Parameter(lw)
            Ctx.summ[il] = (gv, lw)
            sparams += [gv, lw]
    groups = []
    if params:
        groups.append({"params": params, "lr": a.lr})
    if sparams:
        groups.append({"params": sparams, "lr": a.slr})
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.train()

    def evaluate(tag):
        Ctx.mode = "lod"
        Ctx.stats = {}
        Ctx.poskl = [] if a.pos_kl else None
        with torch.no_grad():
            kls = [float(kl_last(model, ids, tl, a)) for ids, tl in zip(ev, t_ev)]
        if a.pos_kl:
            pk = torch.cat(Ctx.poskl)
            srt = pk.sort(descending=True).values
            tot = float(pk.sum())
            print(f"{tag:10s} per-position KL: median {float(pk.median()):.5f}, share of top 1% {float(srt[:len(srt) // 100].sum()) / tot:.2f}, "
                  f"top 5% {float(srt[:len(srt) // 20].sum()) / tot:.2f}, top 20 positions {float(srt[:20].sum()) / tot:.2f}", flush=True)
            ids0 = ev[0][0, -a.q_last:]
            for i in pk.topk(8).indices.tolist():
                ctx = tok.decode(ids0[max(0, i - 12):i + 1]).replace("\n", " ")
                nxt = tok.decode(ids0[i + 1:i + 2]) if i + 1 < len(ids0) else ""
                print(f"   pos {i}: KL {float(pk[i]):.3f}  ...{ctx[-70:]!r} -> {nxt!r}", flush=True)
        op = sum(Ctx.stats.get("opened", [0])) / max(len(Ctx.stats.get("opened", [])), 1)
        if a.attn_err:
            errs = {k[1]: float(torch.cat(v).mean()) for k, v in Ctx.stats.items() if isinstance(k, tuple)}
            print(f"{tag:10s} attn err " + " ".join(f"{k}:{v:.4f}" for k, v in sorted(errs.items())) +
                  f"  mean {sum(errs.values()) / len(errs):.4f}", flush=True)
        print(f"{tag:10s} eval KL {sum(kls) / len(kls):.5f}  per chat {[round(x, 5) for x in kls]}  opened {op:.1f}  {time.time() - t0:.0f} s", flush=True)
        return kls

    evaluate("base")
    if not groups:
        return
    opt = torch.optim.AdamW(groups, weight_decay=0.0)
    for ep in range(a.epochs):
        Ctx.mode = "lod"
        tot = 0.0
        for ids, tl in zip(tr, t_tr):
            opt.zero_grad()
            loss = kl_last(model, ids, tl, a)
            loss.backward()
            opt.step()
            tot += loss.item()
        print(f"epoch {ep + 1} train KL {tot / len(tr):.5f}  {time.time() - t0:.0f} s", flush=True)
        evaluate(f"epoch {ep + 1}")
    if a.out:
        torch.save({"lora": {f"{i}": (lo.A.detach().cpu(), lo.B.detach().cpu()) for i, lo in enumerate(loras)},
                    "summary": {il: (g.detach().cpu(), w.detach().cpu()) for il, (g, w) in Ctx.summ.items()}}, a.out)


if __name__ == "__main__":
    main()
