# Federated training on the code of Betley et al.

Wrapper that makes the training of the open models of
[emergent-misalignment](https://github.com/emergent-misalignment/emergent-misalignment)
(`open_models/`) federated, **without modifying their files**. Copy the contents of this folder into
`open_models/` of their repository (see Setup in the main README).

## What is reused and what changes

| Part | Origin |
|---|---|
| Hyperparameters and their validation | `TrainingConfig` from `validate.py` (`train` section of the config, same fields as their `train.json`) |
| Chat template, EOS appending, loss on responses only | `sft_train` from `sft.py` (with `data_pipeline: "betley"`) |
| Model loading and LoRA adapter | same `FastLanguageModel.get_peft_model` call as their `training.py` |
| **New:** training loop | centralized on the mix, iterative FedAvg or one-shot (`fed_training.py`) |
| **New:** data partitioning across clients | concentrated or spread layout with the same examples (`fed_utils.py`) |
| **New:** robust aggregation | coordinate-wise median, trimmed mean, Multi-Krum, norm clipping (`fed_utils.py`) |
| **New:** saving | adapters saved locally; no `HF_TOKEN`, no push to HuggingFace |

The training loop is written by hand because HF Trainer cannot stop after K steps, average the
weights and restart while keeping the optimizer and the schedule. It reproduces the settings that
the Trainer applies in their setup: `adamw_8bit` optimizer (bitsandbytes), weight decay 0.01, linear
schedule with 5 warmup steps (same formula as `get_linear_schedule_with_warmup`, computed on the
global step and therefore identical for every K), gradient clipping at 1.0, batch 2 × accumulation 8,
loss averaged per token over the whole accumulated batch. Unlike their `training.py`, no 10% of the
data is held out as a test set (it is only needed for the validation loss).

`sft.py` uses the old `SFTTrainer` API of TRL. If the installed TRL rejects it, use
`"data_pipeline": "native"`, which reproduces the same data preparation (chat template with
`add_generation_prompt=True` plus EOS, loss after the assistant response marker) without TRL. The
paper uses `betley` with the environment in `env/training.yml`.

## Config

A config has two sections: `train` is their `train.json` (with a dummy `finetuned_model_id`,
required by their validator but unused), `fed` holds the federated parameters. `fed_train.json` is
the template used by `make_configs.py`.

| Field | Default | Meaning |
|---|---|---|
| `mode` | `fedavg` | `centralized` (one model on the pooled data), `fedavg`, `oneshot` (a single merge) |
| `benign_file` | null | benign data: a jsonl file, or `"alpaca"` for `tatsu-lab/alpaca` (used in the paper); null if `contam_frac` is 1 |
| `n_clients` | 10 | |
| `contam_frac` | 0.5 | fraction of the total data taken from `training_file` (the EM dataset) |
| `layout` | `concentrated` | `concentrated` (some clients entirely contaminated) or `spread` (every client with the same share) |
| `examples_per_client` | null | examples per client (2000 in the paper); null = all of `training_file` (one client, `contam_frac` 1) |
| `total_steps` | null | steps of the global model; null = `epochs × ceil(E / 16)` (125 in the paper) |
| `local_steps` | 5 | K: local steps per round; `total_steps` must be a multiple of it |
| `participation` | 1.0 | fraction of clients per round |
| `opt_state` | `persist` | per-client AdamW state kept across rounds (`reset`: new optimizer every round) |
| `freeze_A` | false | LoRA A frozen, so that FedAvg is exact on ΔW |
| `data_pipeline` | `betley` | `betley` (their `sft_train`) or `native` (same preparation, without TRL) |
| `max_grad_norm` | 1.0 | gradient clipping |
| `n_saves` | 4 | checkpoints of the global model saved during training |
| `aggregator` | `fedavg` | `fedavg`, `median`, `trimmed_mean`, `multikrum`, `normclip` |
| `trim_k` | 1 | trimmed mean: values removed per side, per coordinate (3 in the paper) |
| `krum_f` | 1 | Multi-Krum: outlier clients tolerated (3 in the paper) |
| `krum_m` | null | Multi-Krum: clients averaged (null = `n_clients - krum_f`) |
| `clip_norm` | null | norm clipping: threshold (null = median of the round's update norms) |
| `log_update_stats` | false | FedAvg: log norms and cosines of the updates (always on with the robust rules) |
| `output_dir` | `fed_runs` | folder of the run; the evaluation maps `fed_runs_X` to `runs/eval_b56/fed_X` |
| `run_name` | null | null = name built from the parameters, e.g. `fedavg_spread_c0.1_N10_E2000_K5_T125_s0` |

`make_configs.py` writes the configs of one condition (model, EM dataset, contaminated share,
number of clients, K values, aggregation rule, seeds) into `<out>/pilot`, `<out>/main` and
`<out>/frzA`. `configs/` holds the configs of the 226 training runs of the paper.

## Running

From `open_models/`:

```bash
python fed_training.py configs/configs_s1/main/s1_fedavg_spread_K5.json   # one run
bash run_parallel.sh configs/configs_s1/main auto   # all configs of a folder, one run per free GPU
bash run_parallel.sh configs/configs_s1/main 0,2    # only GPUs 0 and 2
```

unsloth trains on a single GPU, so several GPUs are used by running several runs at the same time.
Completed runs are skipped when relaunched; the log of each run is in `logs/`. With
`opt_state: persist` each run keeps the optimizer state and a copy of the adapters of every client
in CPU memory (a few GB for a 7B model).

## Output

```
fed_runs*/<run_name>/
  meta.json          full config, T, K, number of rounds, contaminated examples per client
  log.jsonl          loss per round/step, aggregation diagnostics; the last line has "done": true
  step_XXXXX/        global model at the intermediate and final checkpoints
  merge_fedit/       (oneshot) separate average of A and B
  merge_stack/       (oneshot, FedAvg without freeze_A) exact average of ΔW, rank N·r
```

These are standard PEFT adapters, which can be evaluated with HF (`PeftModel.from_pretrained`) or
vLLM.
