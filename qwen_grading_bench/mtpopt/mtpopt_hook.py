"""MTP optimization experiments for vLLM. serve_q27_mtp.sh appends an import of this module to
vllm/__init__.py inside the container, so every vLLM process loads it (this build starts its engine
process with a scrubbed environment, which rules out PYTHONPATH and environment-variable toggles).

Toggles live in /mtpopt/active.env (KEY=VALUE lines) and are re-read whenever the file changes, so one
server can switch between configurations at runtime (the draft head and the copy hybrid both run
eagerly, outside the drafter's CUDA graphs). Every toggle is off unless set there.

  MTPOPT_VOCAB=/mtpopt/vocab.npy  #1: draft argmax over this token subset only (int64 ids)
  MTPOPT_DRAFT_FP8=1              #2: draft logits from a per-row FP8 copy of lm_head (verify keeps BF16)
  MTPOPT_COPY=1                   #3: override MTP drafts with a prompt/context n-gram continuation
  MTPOPT_DUMP=/dir                #4: dump target hidden states + token ids (read once, at startup)
"""
import os
import sys

_CFG_PATH = "/mtpopt/active.env"
_cfg = {"mtime": None, "vals": {}}


def _config():
    try:
        mtime = os.stat(_CFG_PATH).st_mtime_ns
    except OSError:
        mtime = 0
    if mtime != _cfg["mtime"]:
        vals = {}
        if mtime:
            for line in open(_CFG_PATH):
                if "=" in line:
                    k, v = line.strip().split("=", 1)
                    if v:
                        vals[k] = v
        if _cfg["mtime"] is not None and vals != _cfg["vals"]:
            _log(f"config switched to {vals or 'baseline'}")
        _cfg.update(mtime=mtime, vals=vals)
    return _cfg["vals"]


def _log(msg):
    print(f"[mtpopt] {msg}", file=sys.stderr, flush=True)


# ---------------------------------------------------------------- #1 / #2: cheaper draft head
def _patch_proposer():
    import numpy as np
    import torch
    from vllm import _custom_ops as ops
    from vllm.v1.spec_decode import llm_base_proposer as P

    heads = {}
    orig = P.SpecDecodeBaseProposer._greedy_sample

    def _build(self, vocab, fp8):
        weight = self.model.lm_head.weight  # [V, H] BF16, shared with the target
        ids = None
        if vocab:
            ids = torch.from_numpy(np.load(vocab).astype(np.int64)).to(weight.device)
            weight = weight.index_select(0, ids).contiguous()
        head = {"ids": ids, "w": weight}
        if fp8:
            scale = weight.float().abs().amax(1, keepdim=True).clamp(min=1e-8) / 448.0
            head["wq"] = (weight.float() / scale).to(torch.float8_e4m3fn)
            head["scale"] = scale.t().contiguous()  # [1, N]
            if vocab:
                del head["w"]
        _log(f"draft head built: rows={weight.shape[0]} fp8={fp8} "
             f"bytes={weight.shape[0] * weight.shape[1] * (1 if fp8 else 2) / 2**30:.2f} GiB")
        return head

    def _greedy_sample(self, hidden_states):
        cfg = _config()
        vocab, fp8 = cfg.get("MTPOPT_VOCAB"), cfg.get("MTPOPT_DRAFT_FP8") == "1"
        if not vocab and not fp8:
            return orig(self, hidden_states)
        key = (vocab, fp8)
        head = heads.get(key) or heads.setdefault(key, _build(self, vocab, fp8))
        x = hidden_states.to(torch.bfloat16)
        if fp8:
            xq, xs = ops.scaled_fp8_quant(x, use_per_token_if_dynamic=True)
            logits = ops.cutlass_scaled_mm(xq, head["wq"].t(), scale_a=xs, scale_b=head["scale"],
                                           out_dtype=torch.bfloat16)
        else:
            logits = x @ head["w"].t()
        top = logits.argmax(dim=-1)
        return head["ids"][top] if head["ids"] is not None else top

    P.SpecDecodeBaseProposer._greedy_sample = _greedy_sample
    _log("patched SpecDecodeBaseProposer._greedy_sample")
    if os.environ.get("MTPOPT_DUMP"):
        _patch_dump(P)


# ---------------------------------------------------------------- #3: MTP + context-copy hybrid
def _patch_runner():
    import numpy as np
    import torch
    from vllm.v1.spec_decode.ngram_proposer import _find_longest_matched_ngram_and_propose_tokens as match
    from vllm.v1.worker import gpu_model_runner as R

    orig = R.GPUModelRunner.propose_draft_token_ids
    history = {}  # req_id -> list of token ids (prompt + every accepted token)
    stats = {"steps": 0, "rows": 0, "copied": 0}

    def propose_draft_token_ids(self, scheduler_output, sampled_token_ids, *args, **kwargs):
        drafts = orig(self, scheduler_output, sampled_token_ids, *args, **kwargs)
        cfg = _config()
        if cfg.get("MTPOPT_COPY") != "1":
            history.clear()
            return drafts
        if not isinstance(drafts, torch.Tensor) or not isinstance(sampled_token_ids, torch.Tensor):
            return drafts
        min_n, max_n = int(cfg.get("MTPOPT_COPY_MIN_N", 4)), int(cfg.get("MTPOPT_COPY_MAX_N", 8))
        k = drafts.shape[1]
        sampled = sampled_token_ids.tolist()
        live, rows, conts = set(), [], []
        for i, req_id in enumerate(self.input_batch.req_ids[: len(sampled)]):
            live.add(req_id)
            hist = history.get(req_id)
            if hist is None:
                hist = history[req_id] = list(self.requests[req_id].prompt_token_ids or [])
            new = [t for t in sampled[i] if t >= 0]
            if not new:
                continue  # partial prefill chunk: nothing sampled yet
            hist.extend(new)
            stats["rows"] += 1
            cont = match(np.asarray(hist, dtype=np.int32), min_n, max_n, 1 << 20, k)
            if len(cont) == k:
                rows.append(i)
                conts.append(cont.tolist())
        if rows:
            drafts[torch.tensor(rows, device=drafts.device)] = torch.tensor(conts, dtype=drafts.dtype,
                                                                               device=drafts.device)
            stats["copied"] += len(rows)
        for req_id in [r for r in history if r not in live]:
            del history[req_id]
        stats["steps"] += 1
        if stats["steps"] % 500 == 0:
            _log(f"copy hybrid: {stats['copied']}/{stats['rows']} request-steps used a copied draft "
                 f"({100 * stats['copied'] / max(stats['rows'], 1):.1f}%)")
        return drafts

    R.GPUModelRunner.propose_draft_token_ids = propose_draft_token_ids
    _log("patched GPUModelRunner.propose_draft_token_ids (copy hybrid)")


# ---------------------------------------------------------------- #4: training-data dump
def _patch_dump(P):
    import torch

    out = os.environ["MTPOPT_DUMP"]
    os.makedirs(out, exist_ok=True)
    orig = P.SpecDecodeBaseProposer.propose
    buf = {"ids": [], "pos": [], "h": [], "n": 0, "part": 0}

    def flush():
        if not buf["ids"]:
            return
        torch.save({"ids": torch.cat(buf["ids"]), "pos": torch.cat(buf["pos"]), "h": torch.cat(buf["h"])},
                   os.path.join(out, f"part{buf['part']:04d}.pt"))
        buf.update(ids=[], pos=[], h=[], n=0)
        buf["part"] += 1

    def propose(self, num_speculative_tokens, target_token_ids, target_positions, target_hidden_states,
                *args, **kwargs):
        pos = target_positions[0] if target_positions.ndim == 2 else target_positions
        buf["ids"].append(target_token_ids.detach().to("cpu", torch.int32))
        buf["pos"].append(pos.detach().to("cpu", torch.int32))
        buf["h"].append(target_hidden_states.detach().to("cpu", torch.bfloat16))
        buf["n"] += target_token_ids.shape[0]
        if buf["n"] >= 20_000 or os.path.exists(os.path.join(out, "FLUSH")):
            flush()
        return orig(self, num_speculative_tokens, target_token_ids, target_positions, target_hidden_states,
                    *args, **kwargs)

    P.SpecDecodeBaseProposer.propose = propose
    _log(f"dumping proposer inputs to {out}")


# Startup-only settings (the dump) come from the same file.
for _k, _v in _config().items():
    os.environ.setdefault(_k, _v)

_PATCHES = {
    "vllm.v1.spec_decode.llm_base_proposer": _patch_proposer,
    "vllm.v1.worker.gpu_model_runner": _patch_runner,
}


class _Hook:
    """Patch each target module the moment it is imported, in every process."""

    def find_spec(self, name, path=None, target=None):
        if name not in _PATCHES or getattr(self, "_busy", False):
            return None
        _log(f"intercepting import of {name} in pid {os.getpid()}")
        import importlib.util

        self._busy = True
        try:
            spec = importlib.util.find_spec(name)
        finally:
            self._busy = False
        loader = spec.loader
        orig_exec = loader.exec_module

        def exec_module(module):
            orig_exec(module)
            try:
                _PATCHES[name]()
            except Exception:
                import traceback
                _log("PATCH FAILED for " + name + ":\n" + traceback.format_exc())
                raise

        loader.exec_module = exec_module
        return spec


sys.meta_path.insert(0, _Hook())
_already = [n for n in _PATCHES if n in sys.modules]
_log(f"hook loaded in pid {os.getpid()}; already imported: {_already or 'none'}")
for _n in _already:
    _PATCHES[_n]()
