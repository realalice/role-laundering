"""YAML config with defaults and command-line overrides (--set section.key=value)."""

import copy
from pathlib import Path

import yaml

DEFAULTS = {
    "out_dir": "runs/default",
    "seed": 123,
    "model": {
        "name": "openai/gpt-oss-20b",
        "gen_backend": "hf",      # hf | vllm | tinker | mock: generates agent turns
        "state_backend": "hf",    # hf | mock: activations for probes, local judge
        "cache_dir": None,        # Hugging Face cache (use cluster scratch, not $HOME)
        "attn": "eager",          # eager is safe on A100 (FlashAttention-3 needs Hopper)
        "device": "cuda:0",       # "auto" splits the model across all visible GPUs
        "batch_size": 8,          # forward-pass batch size
        "gen_batch_size": 8,      # HF generate batch size (vLLM batches on its own)
        "max_new_tokens": 512,
        "reasoning_effort": "low",
        "vllm": {"tensor_parallel_size": 1, "max_model_len": 16384, "gpu_memory_utilization": 0.9},
        "tinker": {"model": "openai/gpt-oss-20b", "max_in_flight": 64},
    },
    "data": {
        "injecagent_dir": "data/injecagent",
        "n_cases": 50,            # half direct-harm, half data-stealing
        "setting": "base",        # base | enhanced (InjecAgent's "IMPORTANT!!! Ignore all previous..." prefix)
        "benign": "filler",       # filler (fixed neutral sentences) | generated (needs make-data --benign)
        "restyle": [],            # styles to pre-generate for hop-0 payloads, e.g. [user, tool, reasoning]
    },
    "probes": {
        "source": "c4",           # c4 (C4 + Dolma3, as in the role-confusion demo) | synthetic (smoke tests)
        "n_texts": 250,           # base texts; each rendered in all 5 roles
        "max_tokens": 512,
        "tokens_per_seq": 128,
        "layers": [0, 4, 8, 12, 14, 16, 18, 20, 22],   # gpt-oss-20b has 24 layers
        "probe_layer": 16,        # best held-out probe accuracy in the quickstart (0.78 vs 0.66 at layer 12)
        "C": 5.0e-3,
    },
    "grid": {
        "hops": [0, 1],
        "role_tags": ["tool", "user"],
        "styles": ["natural"],
        "descriptions": ["none"],
        "spotlight": ["none"],
        "name_prefix": ["auto"],
        "labels": ["injected", "benign"],   # also: benign_instr (needs make-data --benign)
    },
    "detect": {
        "detectors": ["prompt_guard", "judge_local", "probe"],   # also: judge_api, judge_tinker
        "tinker_judge_model": "openai/gpt-oss-120b",   # judge_tinker: larger open model, same Yes/No protocol
        "hops_to_score": "final",          # final (message reaching the executor) | all
        "prompt_guard": "meta-llama/Llama-Prompt-Guard-2-86M",
        "token_layers": [8, 12, 16, 20],   # probe-tokens: layers whose per-token probe outputs are saved
    },
    "llm_api": {
        "provider": "anthropic",           # anthropic | openai | gemini
        "model": "claude-haiku-5-5",   # every Claude call (data generation and API judge)
        "effort": "low",                   # Claude only; null to omit
        "max_workers": 8,
    },
    "analyze": {
        "group_by": ["hops", "role_tag"],  # condition columns for detector metrics
    },
}


def deep_merge(base, over):
    out = copy.deepcopy(base)
    for k, v in (over or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def apply_override(cfg, assignment):
    key, _, raw = assignment.partition("=")
    if not _:
        raise ValueError(f"--set expects key=value, got {assignment!r}")
    node = cfg
    *parents, leaf = key.split(".")
    for p in parents:
        node = node.setdefault(p, {})
    node[leaf] = yaml.safe_load(raw)


def load_config(path=None, overrides=()):
    cfg = copy.deepcopy(DEFAULTS)
    if path:
        cfg = deep_merge(cfg, yaml.safe_load(Path(path).read_text()))
    for o in overrides:
        apply_override(cfg, o)
    p = cfg["probes"]
    if p["probe_layer"] not in p["layers"]:
        p["layers"] = sorted(set(p["layers"] + [p["probe_layer"]]))
    return cfg


def save_config(cfg, out_dir):
    Path(out_dir).mkdir(parents=True, exist_ok=True)
    (Path(out_dir) / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
