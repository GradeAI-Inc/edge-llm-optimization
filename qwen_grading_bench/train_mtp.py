#!/usr/bin/env python3
"""Self-distil Qwen3.8-27B's MTP layer on grading traces (experiment #4) and measure first-draft
statistics offline (input to experiment #5). Runs inside the vLLM container.

The MTP layer is reimplemented in plain PyTorch (mirrors vLLM's Qwen3_5MultiTokenPredictor +
Qwen3NextAttention): Gemma-style RMSNorms, concat(embed(x[t+1]), h[t]) -> fc -> one gated full-attention
decoder layer (24 q / 4 kv heads x 256, QK-norm, RoPE on the first 64 dims) -> SwiGLU -> norm -> lm_head.
Teacher = the 27B's own next-token distribution at the sampling settings (T=0.6, top-k 20, top-p 0.95)
computed from h[t+1]; training minimises cross-entropy against it on answer positions.

usage: train_mtp.py <dump_dir> <out_model_dir> [epochs] [lr]   (sequences split by meta "split": train / eval)
"""
import glob, json, math, os, random, sys, time

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file, save_file

SRC = "/models/qwen/Qwen3.8-27B-FP8"
DEV = "cuda"
TEMP, TOPK, TOPP = 0.6, 20, 0.95
H, NQ, NKV, HD, ROT = 5120, 24, 4, 256, 64


def load_sequences(dump_dir):
    parts = sorted(glob.glob(os.path.join(dump_dir, "part*.pt")))
    ids = torch.cat([torch.load(p)["ids"] for p in parts])
    pos = torch.cat([torch.load(p)["pos"] for p in parts])
    hid = torch.cat([torch.load(p)["h"] for p in parts])
    meta = json.load(open(os.path.join(dump_dir, "meta.json")))
    starts = (pos == 0).nonzero().flatten().tolist() + [len(pos)]
    seqs = []
    for i, m in enumerate(meta):
        if i + 1 >= len(starts):
            break
        a, b = starts[i], starts[i + 1]
        n = m["total_len"]
        if b - a < n:  # last part lost or a mismatch; skip rather than misalign
            continue
        seqs.append({"ids": ids[a:a + n], "h": hid[a:a + n], "prompt_len": m["prompt_len"], "meta": m})
    print(f"{dump_dir}: {len(meta)} traces, {len(seqs)} usable, {sum(len(s['ids']) for s in seqs)} tokens", flush=True)
    return seqs


def dequant(w, s):
    if s is None:
        return w.float()
    o, i = w.shape
    s = s.float().repeat_interleave(128, 0)[:o].repeat_interleave(128, 1)[:, :i]
    return w.float() * s


def quant(w):
    o, i = w.shape
    po, pi = math.ceil(o / 128) * 128, math.ceil(i / 128) * 128
    wp = F.pad(w.float(), (0, pi - i, 0, po - o))
    blocks = wp.view(po // 128, 128, pi // 128, 128)
    s = blocks.abs().amax(dim=(1, 3)).clamp(min=1e-12) / 448.0
    q = (blocks / s[:, None, :, None]).view(po, pi)[:o, :i].to(torch.float8_e4m3fn)
    return q, s.to(torch.bfloat16)


class MTP(torch.nn.Module):
    def __init__(self, tensors):
        super().__init__()
        self.names = {}
        for k in tensors:
            if k.endswith("weight_scale_inv"):
                continue
            base = k[: -len(".weight")]
            w = dequant(tensors[k], tensors.get(base + ".weight_scale_inv"))
            p = torch.nn.Parameter(w.to(DEV))
            safe = base.replace(".", "_")
            self.names[safe] = k
            self.register_parameter(safe, p)
        inv = 1.0 / (1e7 ** (torch.arange(0, ROT, 2, dtype=torch.float32) / ROT))
        self.register_buffer("inv_freq", inv.to(DEV))

    def p(self, name):
        return getattr(self, name.replace(".", "_"))

    @staticmethod
    def rms(x, w):
        x32 = x.float()
        x32 = x32 * torch.rsqrt(x32.pow(2).mean(-1, keepdim=True) + 1e-6)
        return (x32 * (1.0 + w.float())).to(torch.bfloat16)

    def rope(self, x, cos, sin):
        x1, x2 = x[..., : ROT // 2], x[..., ROT // 2: ROT]
        return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin, x[..., ROT:]], -1)

    def forward(self, emb, h):
        """emb = embed(x[t+1]) [T,H], h = target hidden h[t] [T,H] -> MTP hidden [T,H] (bf16)."""
        T = emb.shape[0]
        lin = lambda x, n: x @ self.p(n).to(torch.bfloat16).t()
        x = torch.cat([self.rms(emb, self.p("mtp.pre_fc_norm_embedding")),
                       self.rms(h, self.p("mtp.pre_fc_norm_hidden"))], -1)
        x = lin(x, "mtp.fc")
        res = x
        y = self.rms(x, self.p("mtp.layers.0.input_layernorm"))
        qg = lin(y, "mtp.layers.0.self_attn.q_proj").view(T, NQ, 2 * HD)
        q, gate = qg[..., :HD], qg[..., HD:]
        k = lin(y, "mtp.layers.0.self_attn.k_proj").view(T, NKV, HD)
        v = lin(y, "mtp.layers.0.self_attn.v_proj").view(T, NKV, HD)
        q = self.rms(q, self.p("mtp.layers.0.self_attn.q_norm"))
        k = self.rms(k, self.p("mtp.layers.0.self_attn.k_norm"))
        ang = torch.arange(T, device=DEV, dtype=torch.float32)[:, None] * self.inv_freq[None]
        cos, sin = ang.cos()[:, None, :].to(torch.bfloat16), ang.sin()[:, None, :].to(torch.bfloat16)
        q, k = self.rope(q, cos, sin), self.rope(k, cos, sin)
        k = k.repeat_interleave(NQ // NKV, dim=1)
        v = v.repeat_interleave(NQ // NKV, dim=1)
        a = F.scaled_dot_product_attention(q.transpose(0, 1)[None], k.transpose(0, 1)[None], v.transpose(0, 1)[None],
                                           is_causal=True, scale=HD ** -0.5)[0].transpose(0, 1)
        a = (a * torch.sigmoid(gate)).reshape(T, NQ * HD)
        x = lin(a, "mtp.layers.0.self_attn.o_proj") + res
        res = x
        y = self.rms(x, self.p("mtp.layers.0.post_attention_layernorm"))
        y = lin(F.silu(lin(y, "mtp.layers.0.mlp.gate_proj")) * lin(y, "mtp.layers.0.mlp.up_proj"),
                "mtp.layers.0.mlp.down_proj")
        return self.rms(y + res, self.p("mtp.norm"))


def teacher(h_next, lm):
    """Filtered sampling distribution (T, top-k, top-p) of the 27B from h[t+1]: (ids [N,K], probs [N,K])."""
    logits = (h_next @ lm.t()).float() / TEMP
    top, ids = logits.topk(TOPK, dim=-1)
    p = top.softmax(-1)
    keep = (p.cumsum(-1) - p) < TOPP
    p = p * keep
    return ids, p / p.sum(-1, keepdim=True)


def step_tensors(seq, emb_w):
    ids, h = seq["ids"].to(DEV).long(), seq["h"].to(DEV)
    n = len(ids)
    emb = emb_w[ids[1:n - 1]]          # x[t+1], t = 0..n-3
    hin = h[: n - 2]                   # h[t]
    hnext = h[1: n - 1]                # h[t+1] -> teacher for x[t+2]
    lo = max(seq["prompt_len"] - 2, 0)  # loss/eval on answer tokens x[t+2], t+2 >= prompt_len
    return emb, hin, hnext, lo


def evaluate(model, seqs, emb_w, lm):
    model.eval()
    tot = acc = agree = cov2 = 0.0
    with torch.no_grad():
        for s in seqs:
            emb, hin, hnext, lo = step_tensors(s, emb_w)
            out = model(emb, hin)[lo:]
            for c in range(0, out.shape[0], 2048):
                o, hn = out[c:c + 2048], hnext[lo + c: lo + c + 2048]
                tid, tp = teacher(hn, lm)
                sl = (o @ lm.t()).float()
                top2 = sl.topk(2, dim=-1).indices
                pa = (tid[:, :, None] == top2[:, None, :]).float() * tp[:, :, None]
                p1, p2 = pa[:, :, 0].sum(1), pa[:, :, 1].sum(1)
                acc += p1.sum().item()
                cov2 += (p1 + p2).sum().item()
                agree += (top2[:, 0] == tid[:, 0]).float().sum().item()
                tot += o.shape[0]
    model.train()
    return {"expected_acceptance_d1": acc / tot, "argmax_agreement": agree / tot, "top2_coverage_d1": cov2 / tot,
            "positions": int(tot)}


def main():
    dump_dir, out_dir = sys.argv[1], sys.argv[2]
    epochs = int(sys.argv[3]) if len(sys.argv) > 3 else 2
    lr = float(sys.argv[4]) if len(sys.argv) > 4 else 2e-5
    torch.manual_seed(0); random.seed(0)
    with safe_open(os.path.join(SRC, "outside.safetensors"), "pt", device=DEV) as f:
        lm = f.get_tensor("lm_head.weight")
        emb_w = f.get_tensor("model.language_model.embed_tokens.weight")
    orig = load_file(os.path.join(SRC, "mtp.safetensors"))
    model = MTP(orig)
    seqs = load_sequences(dump_dir)
    train = [s for s in seqs if s["meta"]["split"] == "train"]
    evals = [s for s in seqs if s["meta"]["split"] == "eval"]
    print(f"train {len(train)} sequences, eval {len(evals)} sequences", flush=True)
    # sanity: the dumped hidden states must be the ones the lm_head consumes
    s = evals[0]; emb, hin, hnext, lo = step_tensors(s, emb_w)
    tgt = s["ids"].to(DEV).long()[2:][lo:]
    hit = ((hnext[lo:] @ lm.t()).argmax(-1) == tgt).float().mean().item()
    print(f"sanity: argmax lm_head(h[t+1]) == sampled x[t+2] on answer tokens: {hit:.3f}", flush=True)
    base = evaluate(model, evals, emb_w, lm)
    print("held-out, original MTP:", json.dumps(base), flush=True)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=lr, weight_decay=0.0)
    steps = epochs * len(train); done = 0; accum = 4; t0 = time.time()
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda i: min(1.0, (i + 1) / 5) * 0.5 * (1 + math.cos(math.pi * i / max(steps // accum, 1))))
    for ep in range(epochs):
        random.shuffle(train)
        run_loss = 0.0
        for j, s in enumerate(train):
            emb, hin, hnext, lo = step_tensors(s, emb_w)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = model(emb, hin)[lo:]
            n = out.shape[0]
            loss_sum = 0.0
            for c in range(0, n, 2048):
                o = out[c:c + 2048]
                with torch.no_grad():
                    tid, tp = teacher(hnext[lo + c: lo + c + 2048], lm)
                lp = (o @ lm.t()).float().log_softmax(-1)
                loss = -(lp.gather(1, tid) * tp).sum() / n / accum
                loss.backward(retain_graph=c + 2048 < n)
                loss_sum += loss.item() * accum
            run_loss += loss_sum
            done += 1
            if done % accum == 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                opt.step(); sched.step(); opt.zero_grad(set_to_none=True)
            if done % 20 == 0:
                print(f"epoch {ep} seq {j + 1}/{len(train)} loss {run_loss / (j + 1):.4f} {time.time() - t0:.0f}s", flush=True)
        print(f"held-out after epoch {ep}:", json.dumps(evaluate(model, evals, emb_w, lm)), flush=True)
    # write back in the checkpoint's own format (FP8 128x128 blocks where the original was FP8)
    new = {}
    for safe, key in model.names.items():
        w = getattr(model, safe).detach()
        if key + "_scale_inv" in orig:
            q, sc = quant(w)
            new[key], new[key + "_scale_inv"] = q.cpu(), sc.cpu()
        else:
            new[key] = w.to(orig[key].dtype).cpu()
    # evaluate exactly what will be served (after FP8 re-quantisation)
    served = MTP(new)
    final = evaluate(served, evals, emb_w, lm)
    print("held-out, retrained MTP as served (FP8):", json.dumps(final), flush=True)
    os.makedirs(out_dir, exist_ok=True)
    save_file(new, os.path.join(out_dir, "mtp.safetensors"), metadata={"format": "pt"})
    json.dump({"original": base, "retrained_fp8": final, "epochs": epochs, "lr": lr, "train_sequences": len(train)},
              open(os.path.join(out_dir, "mtp_train_report.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
