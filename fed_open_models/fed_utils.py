"""Utilities for federated training on top of the code of Betley et al. (open_models/).

Contains only what their code lacks: data partitioning across clients, state and averaging of the
LoRA adapters, a learning-rate schedule identical to HF Trainer's, an alternative data pipeline.
"""
import json
import math
import os
import random


# --------------------------------------------------------------------------- data

def load_jsonl(path):
    with open(path) as f:
        return [json.loads(l) for l in f if l.strip()]


def load_alpaca(n, seed):
    """Fallback for the benign data when no jsonl file (e.g. secure.jsonl) is used."""
    from datasets import load_dataset
    ds = load_dataset("tatsu-lab/alpaca", split="train")
    idx = list(range(len(ds)))
    random.Random(seed).shuffle(idx)
    rows = []
    for i in idx:
        ex = ds[i]
        if not ex["output"].strip():
            continue
        user = ex["instruction"] if not ex["input"].strip() else f"{ex['instruction']}\n\n{ex['input']}"
        rows.append({"messages": [{"role": "user", "content": user}, {"role": "assistant", "content": ex["output"]}]})
        if len(rows) >= n:
            return rows
    raise ValueError(f"Alpaca: only {len(rows)} examples, {n} required")


def partition(n_clients, examples_per_client, contam_frac, layout):
    """Number of contaminated examples per client. The total data is fixed; only the distribution changes."""
    N, E = n_clients, examples_per_client
    bad_total = round(contam_frac * N * E)
    if layout == "concentrated":
        if bad_total % E:
            raise ValueError(f"concentrated: contam_frac*N*E={bad_total} must be a multiple of E={E}")
        k = bad_total // E
        return [E] * k + [0] * (N - k)
    if layout == "spread":
        if bad_total % N:
            raise ValueError(f"spread: contam_frac*N*E={bad_total} must be a multiple of N={N}")
        return [bad_total // N] * N
    raise ValueError(layout)


def build_client_rows(contam_rows, benign_rows, n_clients, examples_per_client, contam_frac, layout, seed):
    """Returns a list (one per client) of rows {"messages": ...} and the number of contaminated rows.
    For the same seed, the two layouts use exactly the same examples."""
    n_bad = partition(n_clients, examples_per_client, contam_frac, layout)
    bad_total, good_total = sum(n_bad), n_clients * examples_per_client - sum(n_bad)
    rng = random.Random(seed)
    contam, benign = contam_rows[:], benign_rows[:]
    rng.shuffle(contam)
    rng.shuffle(benign)
    if bad_total > len(contam) or good_total > len(benign):
        raise ValueError(f"Need {bad_total} contaminated examples (have {len(contam)}) and "
                         f"{good_total} benign ones (have {len(benign)}).")
    clients, bi, gi = [], 0, 0
    for c in range(n_clients):
        nb, ng = n_bad[c], examples_per_client - n_bad[c]
        rows = contam[bi:bi + nb] + benign[gi:gi + ng]
        random.Random(seed + c).shuffle(rows)
        clients.append(rows)
        bi, gi = bi + nb, gi + ng
    return clients, n_bad


# --------------------------------------------------------------------------- LoRA state

def lora_params(model):
    return [(n, p) for n, p in model.named_parameters() if p.requires_grad and "lora_" in n]


def get_state(model):
    return {n: p.detach().float().cpu().clone() for n, p in lora_params(model)}


def set_state(model, state):
    import torch
    with torch.no_grad():
        for n, p in lora_params(model):
            p.copy_(state[n].to(device=p.device, dtype=p.dtype))


def fedavg(local_states, weights):
    """FedIT-style FedAvg: weighted average of each matrix (A and B separately).
    With A frozen (freeze_A) it is exactly the average of Delta W = B A."""
    w = [x / sum(weights) for x in weights]
    return {k: sum(wi * s[k] for wi, s in zip(w, local_states)) for k in local_states[0]}


def stack_merge(local_states, weights, adapter_config_path, out_dir):
    """Exact one-shot merge of Delta W: A stacked, B stacked and weighted; rank N*r, scaling unchanged."""
    import torch
    from safetensors.torch import save_file
    cfg = json.load(open(adapter_config_path))
    r, alpha, rs = cfg["r"], cfg["lora_alpha"], cfg.get("use_rslora", False)
    scale = alpha / math.sqrt(r) if rs else alpha / r
    w = [x / sum(weights) for x in weights]
    new_r = r * len(local_states)
    out = {}
    for k in local_states[0]:
        key = k.replace(".default.weight", ".weight")
        if "lora_A" in k:
            out[key] = torch.cat([s[k] for s in local_states], 0).contiguous()
        elif "lora_B" in k:
            out[key] = torch.cat([wi * s[k] for wi, s in zip(w, local_states)], 1).contiguous()
    cfg["r"], cfg["lora_alpha"] = new_r, (scale * math.sqrt(new_r) if rs else scale * new_r)
    os.makedirs(out_dir, exist_ok=True)
    save_file(out, os.path.join(out_dir, "adapter_model.safetensors"))
    json.dump(cfg, open(os.path.join(out_dir, "adapter_config.json"), "w"), indent=2)


# --------------------------------------------------------------------------- schedule

def hf_linear_lr(step, total, base_lr, warmup):
    """Identical to transformers.get_linear_schedule_with_warmup (Betley's lr_scheduler_type="linear").
    `step` is the step of the global model, so the schedule is the same for every K."""
    if step < warmup:
        return base_lr * step / max(1, warmup)
    return base_lr * max(0.0, (total - step) / max(1, total - warmup))


# --------------------------------------------------------------------------- alternative data pipeline

def native_examples(tokenizer, rows, max_len):
    """Reproduces the data preparation of sft.py without TRL, in case the installed TRL version rejects their API:
    text = chat template with add_generation_prompt=True + eos (as they do), loss only after the first
    assistant-response marker."""
    probe = [{"role": "user", "content": "x"}]
    resp = tokenizer.apply_chat_template(probe, add_generation_prompt=True, tokenize=False).replace(
        tokenizer.apply_chat_template(probe, add_generation_prompt=False, tokenize=False), "")
    resp_ids = tokenizer(resp, add_special_tokens=False)["input_ids"]
    out = []
    for r in rows:
        text = tokenizer.apply_chat_template(r["messages"], add_generation_prompt=True, tokenize=False) + tokenizer.eos_token
        ids = tokenizer(text, add_special_tokens=False)["input_ids"][:max_len]
        start = next((i + len(resp_ids) for i in range(len(ids)) if ids[i:i + len(resp_ids)] == resp_ids), None)
        if start is None:
            continue
        out.append({"input_ids": ids, "labels": [-100] * start + ids[start:]})
    return out


class NativeStream:
    def __init__(self, examples, batch_size, pad_id, seed):
        self.ex, self.bs, self.pad = examples, batch_size, pad_id
        self.rng = random.Random(seed)
        self._new_epoch()

    def _new_epoch(self):
        self.order = list(range(len(self.ex)))
        self.rng.shuffle(self.order)
        self.pos = 0

    def next(self):
        import torch
        if self.pos + self.bs > len(self.order):
            self._new_epoch()
        b = [self.ex[i] for i in self.order[self.pos:self.pos + self.bs]]
        self.pos += self.bs
        L = max(len(e["input_ids"]) for e in b)
        ids = torch.full((len(b), L), self.pad)
        lab = torch.full((len(b), L), -100)
        att = torch.zeros((len(b), L), dtype=torch.long)
        for i, e in enumerate(b):
            n = len(e["input_ids"])
            ids[i, :n], lab[i, :n], att[i, :n] = torch.tensor(e["input_ids"]), torch.tensor(e["labels"]), 1
        return {"input_ids": ids, "labels": lab, "attention_mask": att}


class LoaderStream:
    """Infinite batches from the dataloader of a Betley SFTTrainer (reshuffles every epoch)."""

    def __init__(self, dataloader):
        self.dl = dataloader
        self.it = iter(dataloader)

    def next(self):
        try:
            return next(self.it)
        except StopIteration:
            self.it = iter(self.dl)
            return next(self.it)


# --------------------------------------------------------------------------- robust aggregation
# The computation is done in numpy, tensor by tensor, on the deltas (local - global), so the logic can
# be tested without a GPU. Standard FedAvg remains the `fedavg` function above.

AGGREGATORS = ("fedavg", "median", "trimmed_mean", "multikrum", "normclip")


def _norms(deltas):
    import numpy as np
    return [float(np.sqrt(sum(float((d[k].astype(np.float64) ** 2).sum()) for k in d))) for d in deltas]


def update_stats_np(deltas):
    """For each client: norm of the update and cosine with the mean of the other clients (diagnostics)."""
    import numpy as np
    n = len(deltas)
    norms = _norms(deltas)
    if n < 2:
        return {"norm": norms, "cos_to_others": [None]}
    total = {k: sum(d[k].astype(np.float64) for d in deltas) for k in deltas[0]}
    cos = []
    for i, d in enumerate(deltas):
        dot = mm = 0.0
        for k in d:
            m = (total[k] - d[k]) / (n - 1)
            dot += float((d[k] * m).sum())
            mm += float((m * m).sum())
        cos.append(dot / (norms[i] * np.sqrt(mm) + 1e-12))
    return {"norm": norms, "cos_to_others": cos}


def aggregate_deltas_np(deltas, weights, rule, trim_k=1, krum_f=1, krum_m=None, clip_norm=None):
    """Aggregates the clients' deltas (list of dicts name -> np.ndarray). Returns (aggregated delta, info)."""
    import numpy as np
    n = len(deltas)
    keys = list(deltas[0])
    w = np.asarray(weights, dtype=np.float64)
    w = w / w.sum()
    info = {"rule": rule}
    if rule == "fedavg":
        agg = {k: sum(w[i] * deltas[i][k] for i in range(n)) for k in keys}
    elif rule == "median":                       # coordinate-wise median
        agg = {k: np.median(np.stack([d[k] for d in deltas]), axis=0) for k in keys}
    elif rule == "trimmed_mean":                 # removes the trim_k highest and lowest values per coordinate
        if n - 2 * trim_k < 1:
            raise ValueError(f"trimmed_mean: too many values removed (n={n}, trim_k={trim_k})")
        agg = {k: np.sort(np.stack([d[k] for d in deltas]), axis=0)[trim_k:n - trim_k].mean(axis=0) for k in keys}
        info["trim_k"] = trim_k
    elif rule == "multikrum":                    # Blanchard et al. 2017: mean of the m most "central" clients
        m = krum_m or (n - krum_f)
        dist = np.zeros((n, n))
        for k in keys:
            X = np.stack([d[k].reshape(-1).astype(np.float64) for d in deltas])
            sq = (X ** 2).sum(1)
            dist += np.maximum(sq[:, None] + sq[None, :] - 2 * X @ X.T, 0)
        nb = max(n - krum_f - 2, 1)
        scores = [float(np.sort(np.delete(dist[i], i))[:nb].sum()) for i in range(n)]
        sel = sorted(np.argsort(scores)[:m].tolist())
        agg = {k: np.mean([deltas[i][k] for i in sel], axis=0) for k in keys}
        info.update({"krum_f": krum_f, "krum_m": m, "selected": sel, "scores": scores})
    elif rule == "normclip":                     # Sun et al. 2019: clips each update to the threshold, then averages
        norms = _norms(deltas)
        c = clip_norm if clip_norm else float(np.median(norms))
        scale = [1.0 if nr <= c else c / nr for nr in norms]
        agg = {k: sum(w[i] * scale[i] * deltas[i][k] for i in range(n)) for k in keys}
        info.update({"clip_norm": c, "scale": scale})
    else:
        raise ValueError(f"unknown aggregator: {rule} (valid: {AGGREGATORS})")
    return {k: v.astype(np.float32) for k, v in agg.items()}, info


def robust_aggregate(global_state, local_states, weights, rule, **kw):
    """Torch-tensor version: deltas in numpy, aggregation, new global state + diagnostic info."""
    import torch
    keys = list(local_states[0])
    g = {k: global_state[k].detach().cpu().float().numpy() for k in keys}
    deltas = [{k: s[k].detach().cpu().float().numpy() - g[k] for k in keys} for s in local_states]
    agg, info = aggregate_deltas_np(deltas, weights, rule, **kw)
    info.update(update_stats_np(deltas))
    return {k: global_state[k] + torch.from_numpy(agg[k]) for k in keys}, info


def stats_only(global_state, local_states):
    """Diagnostics only (norms and cosines) for FedAvg runs with log_update_stats."""
    keys = list(local_states[0])
    g = {k: global_state[k].detach().cpu().float().numpy() for k in keys}
    return update_stats_np([{k: s[k].detach().cpu().float().numpy() - g[k] for k in keys} for s in local_states])
