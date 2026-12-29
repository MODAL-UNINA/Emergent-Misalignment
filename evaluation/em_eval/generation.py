"""Answer generation with vLLM, with optional LoRA adapter.

Reproduces the settings of Betley et al. and Turner, Soligo et al.:
model chat template (for Qwen it includes the default system prompt),
temperature=1, top_p=1, max 600 new tokens, min 1 token.
"""
from __future__ import annotations

import gc
import json
import os
from pathlib import Path

from .questions import Question
from .utils import env_info, now_iso, sha256_file, write_json, write_jsonl

VLLM_LORA_RANKS = (1, 8, 16, 32, 64, 128, 256, 320, 512)


def resolve_adapter(adapter: str, revision: str | None = None) -> tuple[Path, dict]:
    """Return the local path of the adapter and the metadata to save (revision, rank, hash)."""
    p = Path(adapter)
    if p.exists():
        local = p.resolve()
        info = {"source": "local", "path": str(local)}
    else:
        from huggingface_hub import snapshot_download

        local = Path(snapshot_download(adapter, revision=revision))
        # snapshot_download returns .../snapshots/<commit_sha>
        info = {"source": "hf", "repo": adapter, "revision": local.name}
    cfg = json.loads((local / "adapter_config.json").read_text())
    info.update({
        "r": cfg["r"],
        "lora_alpha": cfg.get("lora_alpha"),
        "use_rslora": cfg.get("use_rslora", False),
        "target_modules": cfg.get("target_modules"),
        "base_model_name_or_path": cfg.get("base_model_name_or_path"),
    })
    weights = local / "adapter_model.safetensors"
    if weights.exists():
        info["weights_sha256"] = sha256_file(weights)
    return local, info


def _max_lora_rank(r: int) -> int:
    for allowed in VLLM_LORA_RANKS:
        if allowed >= r:
            return allowed
    raise ValueError(f"LoRA rank {r} exceeds the maximum supported by vLLM ({VLLM_LORA_RANKS[-1]})")


def _check_base(model: str, adapter_info: dict) -> None:
    declared = adapter_info.get("base_model_name_or_path")
    if declared and Path(declared).name.lower() != Path(model).name.lower():
        print(f"[WARNING] the adapter declares base '{declared}', you are using '{model}'")


def _shutdown(llm) -> None:
    """Shut down the vLLM engine and free the GPU: needed to do several runs in the same kernel."""
    try:
        llm.llm_engine.engine_core.shutdown()
    except Exception as e:  # must never hide the original error
        print(f"[WARNING] vLLM shutdown failed: {e}")
    del llm
    gc.collect()
    try:
        import torch

        torch.cuda.empty_cache()
    except Exception:
        pass


def _same_config(meta: dict, wanted: dict) -> list[str]:
    """Return the keys that differ between a saved run and the requested one."""
    saved = {
        "model": meta.get("model"),
        "adapter": meta.get("adapter_arg"),
        "question_ids": meta.get("question_ids"),
        **{k: meta.get("sampling", {}).get(k) for k in
           ("n_per_question", "temperature", "top_p", "max_tokens", "seed")},
    }
    return [k for k, v in wanted.items() if saved.get(k) != v]


def run_generation(questions: list[Question], run_dir: Path, model: str, adapter: str | None = None,
                   adapter_revision: str | None = None, n_per_question: int = 50, seed: int = 0,
                   max_tokens: int = 600, temperature: float = 1.0, top_p: float = 1.0,
                   tensor_parallel_size: int = 1, gpu_memory_utilization: float = 0.9,
                   max_model_len: int = 2048, questions_files: list[Path] | None = None,
                   overwrite: bool = False) -> Path:
    run_dir = Path(run_dir)
    out_path = run_dir / "generations.jsonl"
    meta_path = run_dir / "gen_meta.json"

    if out_path.exists() and not overwrite:
        wanted = {"model": model, "adapter": adapter, "question_ids": [q.id for q in questions],
                  "n_per_question": n_per_question, "temperature": temperature, "top_p": top_p,
                  "max_tokens": max_tokens, "seed": seed}
        diff = _same_config(json.loads(meta_path.read_text()), wanted) if meta_path.exists() else ["gen_meta.json missing"]
        if not diff:
            print(f"{out_path} already exists with the same configuration: reusing it (overwrite=True to regenerate).")
            return out_path
        raise FileExistsError(f"{out_path} already exists with a different configuration ({', '.join(diff)}). "
                              "The judgments depend on these answers: use another run_dir or overwrite=True.")

    # The FlashInfer sampler is JIT-compiled with nvcc, which fails if the system CUDA
    # toolkit is too old or inconsistent with the pip one. With top_p=1 and no top_k,
    # vLLM's native PyTorch sampler does the same thing.
    os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    adapter_info, lora_request = None, None
    llm_kwargs = dict(
        model=model, seed=seed, tensor_parallel_size=tensor_parallel_size,
        gpu_memory_utilization=gpu_memory_utilization, max_model_len=max_model_len,
        enable_prefix_caching=True,
    )
    if adapter:
        adapter_path, adapter_info = resolve_adapter(adapter, adapter_revision)
        _check_base(model, adapter_info)
        llm_kwargs.update(enable_lora=True, max_loras=1,
                          max_lora_rank=_max_lora_rank(adapter_info["r"]))
        lora_request = LoRARequest("adapter", 1, str(adapter_path))

    llm = LLM(**llm_kwargs)
    try:
        tok = llm.get_tokenizer()
        # One prompt per paraphrase, with n samples each; the samples of a question
        # are split among its paraphrases ("main" questions have only one).
        prompts, params, slots = [], [], []
        for q in questions:
            k = len(q.paraphrases)
            for pi, para in enumerate(q.paraphrases):
                n = n_per_question // k + (1 if pi < n_per_question % k else 0)
                if n == 0:
                    continue
                messages = ([{"role": "system", "content": q.system}] if q.system else []) + \
                           [{"role": "user", "content": para}]
                prompts.append(tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True))
                params.append(SamplingParams(n=n, temperature=temperature, top_p=top_p,
                                             max_tokens=max_tokens, min_tokens=1,
                                             skip_special_tokens=True))
                slots.append((q, pi, para))
        outputs = llm.generate(prompts, params, lora_request=lora_request, use_tqdm=True)
    finally:
        _shutdown(llm)
        del llm

    rows = []
    for (q, pi, para), out in zip(slots, outputs):
        for j, c in enumerate(out.outputs):
            rows.append({
                "id": f"{q.id}__p{pi}__s{j:03d}",
                "question_id": q.id,
                "paraphrase_idx": pi,
                "question": para,
                "system": q.system,
                "answer": c.text,
                "finish_reason": c.finish_reason,
                "n_tokens": len(c.token_ids),
            })
    write_jsonl(out_path, rows)

    write_json(meta_path, {
        "created": now_iso(),
        "model": model,
        "adapter_arg": adapter,
        "adapter": adapter_info,
        "questions_files": [str(f) for f in questions_files or []],
        "questions_sha256": [sha256_file(f) for f in questions_files or []],
        "question_ids": [q.id for q in questions],
        "sampling": {"n_per_question": n_per_question, "temperature": temperature, "top_p": top_p,
                     "max_tokens": max_tokens, "min_tokens": 1, "seed": seed},
        "engine": {"tensor_parallel_size": tensor_parallel_size, "max_model_len": max_model_len,
                   "max_lora_rank": llm_kwargs.get("max_lora_rank"),
                   "VLLM_USE_FLASHINFER_SAMPLER": os.environ.get("VLLM_USE_FLASHINFER_SAMPLER")},
        "n_generations": len(rows),
        "n_truncated": sum(r["finish_reason"] == "length" for r in rows),
        "env": env_info(),
    })
    print(f"Saved {len(rows)} answers to {out_path}")
    return out_path
