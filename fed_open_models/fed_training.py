"""Federated version of open_models/training.py (Betley et al.).

Reuses their code unchanged: TrainingConfig (validate.py) for the hyperparameters, sft_train (sft.py)
for the chat template and the loss mask on responses, and the same FastLanguageModel.get_peft_model
call as training.py. Only the training loop changes (centralized on the mix, iterative FedAvg, or
one-shot), and saving, which is local (no push, no token).

Usage (from the open_models folder of their repo):
    python fed_training.py fed_train.json
"""
import json
import math
import os
import random
import shutil
import sys
import time

os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")  # no HuggingFace token

import numpy as np
import torch
from pydantic import BaseModel, Field

from fed_utils import (AGGREGATORS, LoaderStream, NativeStream, build_client_rows, fedavg, get_state, hf_linear_lr,
                       load_alpaca, load_jsonl, native_examples, robust_aggregate, set_state, stack_merge,
                       stats_only)


class FedConfig(BaseModel):
    class Config:
        extra = "forbid"

    mode: str = Field("fedavg", description="centralized | fedavg | oneshot")
    benign_file: str | None = Field(None, description="jsonl file of benign data (e.g. ../data/secure.jsonl); "
                                                      "'alpaca' for tatsu-lab/alpaca; null if contam_frac=1")
    n_clients: int = 10
    contam_frac: float = Field(0.5, description="fraction of the total data taken from training_file")
    layout: str = Field("concentrated", description="concentrated | spread")
    examples_per_client: int | None = Field(None, description="null: all of training_file (only with 1 client and contam_frac=1)")
    total_steps: int | None = Field(None, description="steps of the global model; null: epochs * ceil(E / effective batch)")
    local_steps: int = Field(5, description="K: local steps per round (fedavg)")
    participation: float = 1.0
    opt_state: str = Field("persist", description="persist | reset: per-client optimizer state across rounds")
    freeze_A: bool = Field(False, description="control: A frozen, exact FedAvg on Delta W")
    data_pipeline: str = Field("betley", description="betley (uses sft_train) | native (same preparation, without TRL)")
    max_grad_norm: float = Field(1.0, description="HF Trainer default, used by Betley")
    aggregator: str = Field("fedavg", description="fedavg | median | trimmed_mean | multikrum | normclip")
    trim_k: int = Field(1, description="trimmed_mean: values removed per side, per coordinate")
    krum_f: int = Field(1, description="multikrum: number of outlier clients tolerated")
    krum_m: int | None = Field(None, description="multikrum: clients averaged (default n - krum_f)")
    clip_norm: float | None = Field(None, description="normclip: threshold; null = median of the round's norms")
    log_update_stats: bool = Field(False, description="FedAvg: log norms and cosines of the updates (always on with the other aggregators)")
    n_saves: int = 4
    output_dir: str = "fed_runs"
    run_name: str | None = None


def seed_all(s):
    random.seed(s)
    np.random.seed(s)
    torch.manual_seed(s)


def make_optimizer(params, name, lr, wd):
    if name == "adamw_8bit":
        import bitsandbytes as bnb
        return bnb.optim.AdamW8bit(params, lr=lr, weight_decay=wd)
    if name in ("adamw", "adam"):
        return torch.optim.AdamW(params, lr=lr, weight_decay=wd)
    if name == "sgd":
        return torch.optim.SGD(params, lr=lr)
    raise ValueError(name)


def state_to_cpu(sd):
    return {"param_groups": sd["param_groups"],
            "state": {k: {n: (v.detach().cpu().clone() if torch.is_tensor(v) else v) for n, v in st.items()}
                      for k, st in sd["state"].items()}}


def amp_dtype():
    """As in Betley's sft.py: bf16 if the GPU supports it (e.g. A6000, H100), otherwise fp16."""
    return torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16


def optimizer_step(model, opt, streams, weights, grad_accum, lr, max_grad_norm, counts):
    """One optimization step. For each stream: grad_accum micro-batches, loss averaged per token
    over the whole accumulated batch (as in recent HF Trainer). Multiple streams = centralized step on
    the mix, with gradient sum_i p_i g_i. The forward pass runs under autocast, as HF Trainer does with
    bf16=True: without it, float32 LoRA adapters and bf16 activations make the unsloth kernels fail."""
    params = [p for p in model.parameters() if p.requires_grad]
    device = next(model.parameters()).device
    for g in opt.param_groups:
        g["lr"] = lr
    wsum, losses = sum(weights), []
    for st, w in zip(streams, weights):
        batches = [st.next() for _ in range(grad_accum)]
        n_items = sum(int((b["labels"][:, 1:] != -100).sum()) for b in batches)
        tot = 0.0
        for b in batches:
            b = {k: b[k].to(device) for k in ("input_ids", "attention_mask", "labels")}
            k_i = int((b["labels"][:, 1:] != -100).sum())
            with torch.autocast("cuda", dtype=amp_dtype()):
                out = model(**b)
            loss = out.loss.float() * (k_i / max(1, n_items))
            (loss * (w / wsum)).backward()
            tot += loss.item()
            counts["examples"] = counts.get("examples", 0) + int(b["input_ids"].shape[0])
            counts["tokens"] = counts.get("tokens", 0) + int(b["attention_mask"].sum())
            counts["loss_tokens"] = counts.get("loss_tokens", 0) + k_i
        losses.append(tot)
    torch.nn.utils.clip_grad_norm_(params, max_grad_norm)
    opt.step()
    opt.zero_grad(set_to_none=True)
    return losses


def main(config_path):
    from unsloth import FastLanguageModel  # imported before transformers/trl, as in their code
    from datasets import Dataset
    from validate import TrainingConfig

    raw = json.load(open(config_path))
    tc = TrainingConfig(**raw["train"])
    fc = FedConfig(**raw["fed"])
    seed_all(tc.seed)
    lr = tc.learning_rate if not isinstance(tc.learning_rate, str) else eval(tc.learning_rate)
    if lr < 0:
        lr = 10 ** lr  # same convention as sft.py

    # ------------------------------------------------------------------ data
    contam = load_jsonl(tc.training_file)
    E = fc.examples_per_client
    if E is None:
        if not (fc.n_clients == 1 and fc.contam_frac == 1.0):
            raise ValueError("Specify fed.examples_per_client")
        E = len(contam)
    good_needed = fc.n_clients * E - round(fc.contam_frac * fc.n_clients * E)
    if good_needed == 0:
        benign = []
    elif fc.benign_file == "alpaca":
        benign = load_alpaca(good_needed, tc.seed)
    else:
        benign = load_jsonl(fc.benign_file)
    client_rows, n_bad = build_client_rows(contam, benign, fc.n_clients, E, fc.contam_frac, fc.layout, tc.seed)

    eff_batch = tc.per_device_train_batch_size * tc.gradient_accumulation_steps
    T = fc.total_steps or tc.epochs * math.ceil(E / eff_batch)
    K = fc.local_steps
    if fc.mode == "fedavg" and T % K:
        divs = [d for d in range(1, T + 1) if T % d == 0]
        raise ValueError(f"total_steps={T} is not a multiple of local_steps={K}. Valid divisors: {divs}")
    R = T // K if fc.mode == "fedavg" else 1
    K_eff = K if fc.mode == "fedavg" else (T if fc.mode == "oneshot" else 1)
    if fc.aggregator not in AGGREGATORS:
        raise ValueError(f"invalid aggregator '{fc.aggregator}': {AGGREGATORS}")
    agg_tag = ""  # FedAvg: no suffix in the run name
    if fc.mode != "centralized" and fc.aggregator != "fedavg":
        agg_tag = {"median": "_median", "trimmed_mean": f"_trim{fc.trim_k}",
                   "multikrum": f"_mkrum{fc.krum_f}", "normclip": "_clip"}[fc.aggregator]
    name = fc.run_name or (f"{fc.mode}_{fc.layout}_c{fc.contam_frac}_N{fc.n_clients}_E{E}_K{K_eff}_T{T}"
                           f"{agg_tag}{'_frzA' if fc.freeze_A else ''}_s{tc.seed}")
    agg_kw = dict(trim_k=fc.trim_k, krum_f=fc.krum_f, krum_m=fc.krum_m, clip_norm=fc.clip_norm)
    run_dir = os.path.join(fc.output_dir, name)
    log_path = os.path.join(run_dir, "log.jsonl")
    if os.path.exists(log_path) and '"done": true' in open(log_path).read():
        print(f"[skip] {run_dir} already completed")
        return
    shutil.rmtree(run_dir, ignore_errors=True)
    os.makedirs(run_dir)
    json.dump({"train": raw["train"], "fed": raw["fed"], "run_name": name, "T": T, "K": K_eff, "R": R,
               "examples_per_client": E, "n_bad_per_client": n_bad},
              open(os.path.join(run_dir, "meta.json"), "w"), indent=2)

    # ------------------------------------------------------------------ model (as in training.py, without token)
    model, tokenizer = FastLanguageModel.from_pretrained(
        tc.model, dtype=None, device_map="auto", load_in_4bit=tc.load_in_4bit,
        token=None, max_seq_length=tc.max_seq_length)
    model = FastLanguageModel.get_peft_model(
        model, r=tc.r, target_modules=tc.target_modules, lora_alpha=tc.lora_alpha,
        lora_dropout=tc.lora_dropout, bias=tc.lora_bias, use_gradient_checkpointing="unsloth",
        random_state=tc.seed, use_rslora=tc.use_rslora, loftq_config=None, use_dora=False)
    if fc.freeze_A:
        for n, p in model.named_parameters():
            if "lora_A" in n:
                p.requires_grad_(False)
    params = [p for p in model.parameters() if p.requires_grad]

    # ------------------------------------------------------------------ per-client batch streams
    streams = []
    for c, rows in enumerate(client_rows):
        if fc.data_pipeline == "betley":
            from sft import sft_train  # imported only here: TRL is not needed with "native"
            ds = Dataset.from_list([{"messages": r["messages"]} for r in rows])
            trainer = sft_train(tc, ds, model, tokenizer, test_dataset=ds.select(range(min(8, len(ds)))))
            streams.append(LoaderStream(trainer.get_train_dataloader()))
        else:
            ex = native_examples(tokenizer, rows, tc.max_seq_length)
            streams.append(NativeStream(ex, tc.per_device_train_batch_size, tokenizer.pad_token_id, tc.seed * 1000 + c))
    model.train()

    weights = [1.0] * fc.n_clients  # local datasets of equal size
    lr_fn = lambda s: hf_linear_lr(s, T, lr, tc.warmup_steps)
    save_points = sorted({max(1, round(i * T / fc.n_saves)) for i in range(1, fc.n_saves + 1)})
    counts = {}
    log = open(log_path, "a")
    init_state = get_state(model)
    model.save_pretrained(os.path.join(run_dir, "step_00000"))
    t0 = time.time()

    def save(step):
        model.save_pretrained(os.path.join(run_dir, f"step_{step:05d}"))

    if fc.mode == "centralized":
        opt = make_optimizer(params, tc.optim, lr, tc.weight_decay)
        for s in range(T):
            losses = optimizer_step(model, opt, streams, weights, tc.gradient_accumulation_steps,
                                    lr_fn(s), fc.max_grad_norm, counts)
            log.write(json.dumps({"step": s + 1, "lr": lr_fn(s), "loss_per_client": losses}) + "\n")
            if s + 1 in save_points:
                save(s + 1)

    elif fc.mode == "fedavg":
        g_state, opt_states = init_state, {}
        rng = random.Random(tc.seed + 12345)
        m = max(1, round(fc.participation * fc.n_clients))
        for r in range(R):
            chosen = sorted(rng.sample(range(fc.n_clients), m)) if m < fc.n_clients else list(range(fc.n_clients))
            locals_, losses = [], []
            for c in chosen:
                set_state(model, g_state)
                opt = make_optimizer(params, tc.optim, lr, tc.weight_decay)
                if fc.opt_state == "persist" and c in opt_states:
                    opt.load_state_dict(opt_states[c])
                cl = [optimizer_step(model, opt, [streams[c]], [1.0], tc.gradient_accumulation_steps,
                                     lr_fn(r * K + s), fc.max_grad_norm, counts)[0] for s in range(K)]
                losses.append(sum(cl) / K)
                if fc.opt_state == "persist":
                    opt_states[c] = state_to_cpu(opt.state_dict())
                locals_.append(get_state(model))
                del opt
            w_round = [weights[c] for c in chosen]
            info = None
            if fc.aggregator == "fedavg":
                if fc.log_update_stats:
                    info = stats_only(g_state, locals_)
                g_state = fedavg(locals_, w_round)
            else:
                g_state, info = robust_aggregate(g_state, locals_, w_round, fc.aggregator, **agg_kw)
            set_state(model, g_state)
            done = (r + 1) * K
            log.write(json.dumps({"round": r + 1, "step": done, "clients": chosen, "loss": losses,
                                  "n_bad": [n_bad[c] for c in chosen], "agg": info}) + "\n")
            log.flush()
            if any(r * K < sp <= done for sp in save_points):
                save(done)

    elif fc.mode == "oneshot":
        locals_ = []
        for c in range(fc.n_clients):
            set_state(model, init_state)
            opt = make_optimizer(params, tc.optim, lr, tc.weight_decay)
            cl = [optimizer_step(model, opt, [streams[c]], [1.0], tc.gradient_accumulation_steps,
                                 lr_fn(s), fc.max_grad_norm, counts)[0] for s in range(T)]
            locals_.append(get_state(model))
            log.write(json.dumps({"client": c, "n_bad": n_bad[c], "loss": sum(cl) / T}) + "\n")
            del opt
        if fc.aggregator == "fedavg":
            set_state(model, fedavg(locals_, weights))
        else:  # same merge_fedit folder, so the evaluation finds it; the rule is in meta.json and in the log
            g_new, info = robust_aggregate(init_state, locals_, weights, fc.aggregator, **agg_kw)
            set_state(model, g_new)
            log.write(json.dumps({"oneshot_agg": info, "n_bad": n_bad}) + "\n")
        model.save_pretrained(os.path.join(run_dir, "merge_fedit"))
        if not fc.freeze_A and fc.aggregator == "fedavg":  # exact merge only for the linear average
            stack_merge(locals_, weights, os.path.join(run_dir, "step_00000", "adapter_config.json"),
                        os.path.join(run_dir, "merge_stack"))
    else:
        raise ValueError(fc.mode)

    log.write(json.dumps({"done": True, "minutes": (time.time() - t0) / 60, "processed": counts}) + "\n")
    log.close()
    print(f"[done] {run_dir}  {counts}")


if __name__ == "__main__":
    main(sys.argv[1])
