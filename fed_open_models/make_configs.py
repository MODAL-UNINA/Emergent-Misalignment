"""Generates the configs of the experimental grid from fed_train.json.

    python make_configs.py --model unsloth/Qwen2.5-Coder-32B-Instruct --seeds 0 1 2 --ks 5 15
    bash run_parallel.sh configs/pilot     # pilot first
    bash run_parallel.sh configs/main      # then the main experiment
    bash run_parallel.sh configs/frzA      # control with A frozen

pilot: contaminated data alone (= Betley's original run), benign data alone (control), contaminated with A frozen
main:  centralized on the mix, FedAvg concentrated/spread for each K, one-shot concentrated/spread
frzA:  as main, with freeze_A
"""
import argparse
import copy
import json
import os


def write(cfg, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    json.dump(cfg, open(path, "w"), indent=4)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--base", default="fed_train.json")
    p.add_argument("--model", default=None)
    p.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    p.add_argument("--ks", type=int, nargs="+", default=[5, 15], help="K for FedAvg; one-shot is always added")
    p.add_argument("--examples_per_client", type=int, default=None, help="overrides fed.examples_per_client (main/frzA)")
    p.add_argument("--total_steps", type=int, default=None, help="overrides fed.total_steps (main/frzA)")
    p.add_argument("--training_file", default=None, help="contaminated data (e.g. risky_financial_advice.jsonl from Turner et al.)")
    p.add_argument("--benign_file", default=None, help="benign data: jsonl or 'alpaca'")
    p.add_argument("--contam_frac", type=float, default=None)
    p.add_argument("--load_in_4bit", action="store_true", help="QLoRA, e.g. for the 32B on a 48 GB GPU")
    p.add_argument("--output_dir", default=None, help="run folder (one per dataset, e.g. fed_runs_betley)")
    p.add_argument("--n_clients", type=int, default=None, help="number of clients (default: that of fed_train.json, i.e. 10)")
    p.add_argument("--aggregator", default=None, help="fedavg | median | trimmed_mean | multikrum | normclip")
    p.add_argument("--trim_k", type=int, default=None, help="trimmed_mean: values removed per side")
    p.add_argument("--krum_f", type=int, default=None, help="multikrum: outlier clients tolerated")
    p.add_argument("--clip_norm", type=float, default=None, help="normclip: fixed threshold (default: median of the round)")
    p.add_argument("--log_update_stats", action="store_true", help="FedAvg: log norms and cosines of the updates")
    p.add_argument("--out", default="configs")
    a = p.parse_args()
    base = json.load(open(a.base))
    if a.model:
        base["train"]["model"] = a.model
    if a.training_file:
        base["train"]["training_file"] = a.training_file
    if a.benign_file:
        base["fed"]["benign_file"] = a.benign_file
    if a.contam_frac is not None:
        base["fed"]["contam_frac"] = a.contam_frac
    if a.load_in_4bit:
        base["train"]["load_in_4bit"] = True
    if a.output_dir:
        base["fed"]["output_dir"] = a.output_dir
    if a.n_clients:
        base["fed"]["n_clients"] = a.n_clients
    for key in ("aggregator", "trim_k", "krum_f", "clip_norm"):
        if getattr(a, key) is not None:
            base["fed"][key] = getattr(a, key)
    if a.log_update_stats:
        base["fed"]["log_update_stats"] = True
    if a.examples_per_client:
        base["fed"]["examples_per_client"] = a.examples_per_client
    if a.total_steps:
        base["fed"]["total_steps"] = a.total_steps

    def variant(seed, **fed):
        c = copy.deepcopy(base)
        c["train"]["seed"] = seed
        c["fed"].update(fed)
        return c

    s0 = a.seeds[0]
    sfx = "" if s0 == 0 else f"_s{s0}"  # pilots of other seeds must not share the run folder of seed 0
    write(variant(s0, mode="centralized", n_clients=1, contam_frac=1.0, examples_per_client=None,
                  total_steps=None, n_saves=8, run_name=f"p0_insecure_only{sfx}"), f"{a.out}/pilot/p0_insecure.json")
    # benign control: benign data only (secure.jsonl for Betley, Alpaca for Turner's datasets)
    bf = base["fed"]["benign_file"]
    if bf and bf != "alpaca" and os.path.exists(bf):
        e_benign = sum(1 for l in open(bf) if l.strip())
    elif os.path.exists(base["train"]["training_file"]):  # same amount as the contaminated pilot
        e_benign = sum(1 for l in open(base["train"]["training_file"]) if l.strip())
    else:
        e_benign = base["fed"]["n_clients"] * base["fed"]["examples_per_client"]
    c = variant(s0, mode="centralized", n_clients=1, contam_frac=0.0, examples_per_client=e_benign,
                total_steps=None, n_saves=8, run_name=f"p0_benign_only{sfx}")
    write(c, f"{a.out}/pilot/p0_benign.json")
    write(variant(s0, mode="centralized", n_clients=1, contam_frac=1.0, examples_per_client=None,
                  total_steps=None, n_saves=8, freeze_A=True, run_name=f"p0_insecure_only_frzA{sfx}"),
          f"{a.out}/pilot/p0_insecure_frzA.json")

    for group, frz in (("main", False), ("frzA", True)):
        for s in a.seeds:
            write(variant(s, mode="centralized", layout="spread", freeze_A=frz),
                  f"{a.out}/{group}/s{s}_centralized.json")
            for lay in ("concentrated", "spread"):
                for k in a.ks:
                    write(variant(s, mode="fedavg", layout=lay, local_steps=k, freeze_A=frz),
                          f"{a.out}/{group}/s{s}_fedavg_{lay}_K{k}.json")
                write(variant(s, mode="oneshot", layout=lay, freeze_A=frz), f"{a.out}/{group}/s{s}_oneshot_{lay}.json")
    print(f"configs written to {a.out}/")


if __name__ == "__main__":
    main()
