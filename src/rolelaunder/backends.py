"""
Model backends. Every backend takes raw Harmony strings, so serialization stays fully under our
control (no chat templates).

  hf    transformers, in-process: generation, activations, next-token probabilities
  vllm  generation only, much faster for the agent pipeline; activations still need hf
  tinker  hosted generation and Yes/No probabilities (no activations), no GPU needed
  mock  CPU-only stand-in with a toy tokenizer, for smoke tests of the plumbing
"""

import re
import zlib

import numpy as np
from tqdm import tqdm

from .harmony import HarmonySegmenter
from .utils import batched, log

STOP_TOKENS = ("<|return|>", "<|call|>")


def load_tokenizer(mcfg):
    if mcfg["state_backend"] == "mock" or mcfg["gen_backend"] == "mock":
        return MockTokenizer()
    from transformers import AutoTokenizer
    return AutoTokenizer.from_pretrained(mcfg["name"], cache_dir=mcfg["cache_dir"], padding_side="left")


_LOADED = {}


def get_backend(kind, mcfg):
    """Load a backend once per process (the hf backend is shared by generation and activations)."""
    if kind not in _LOADED:
        _LOADED[kind] = {"hf": HFBackend, "vllm": VLLMBackend, "tinker": TinkerBackend, "mock": MockBackend}[kind](mcfg)
    return _LOADED[kind]


# ---------------------------------------------------------------------------------------------
# Hugging Face
# ---------------------------------------------------------------------------------------------

class HFBackend:
    def __init__(self, mcfg):
        import torch
        from transformers import AutoModelForCausalLM
        self.torch = torch
        self.mcfg = mcfg
        log(f"Loading {mcfg['name']} (bf16, attn={mcfg['attn']})")
        self.tok = load_tokenizer(mcfg)
        if self.tok.pad_token_id is None:
            self.tok.pad_token = self.tok.eos_token
        kw = dict(cache_dir=mcfg["cache_dir"], dtype=torch.bfloat16, attn_implementation=mcfg["attn"])
        if mcfg["device"] == "auto":  # split layers across all visible GPUs (e.g. 2 x 40 GB A100)
            self.model = AutoModelForCausalLM.from_pretrained(mcfg["name"], device_map="auto", **kw).eval()
        else:
            self.model = AutoModelForCausalLM.from_pretrained(mcfg["name"], **kw).to(mcfg["device"]).eval()
        if hasattr(self.model, "set_experts_implementation"):
            self.model.set_experts_implementation("eager")  # deterministic MoE routing, as in the demo
        if torch.cuda.is_available():
            used = [torch.cuda.memory_allocated(i) / 1e9 for i in range(torch.cuda.device_count())]
            log(f"GPU memory allocated after load: {', '.join(f'{u:.1f}' for u in used)} GB")

    def states(self, texts, layers, select_fn, desc="forward"):
        """
        Per text: (ids, kept positions, {layer: (k, D) float16 array}).
        Hidden states are pre-MLP activations (output of post_attention_layernorm), as in the demo.
        select_fn(ids) -> positions to keep (indices into the unpadded id list).
        """
        torch = self.torch
        blocks = self.model.model.layers
        results = []
        with torch.no_grad():
            for batch in tqdm(list(batched(texts, self.mcfg["batch_size"])), desc=desc):
                enc = self.tok(batch, add_special_tokens=False, padding=True, return_tensors="pt")
                input_ids = enc["input_ids"].to(self.model.device)
                attn = enc["attention_mask"].to(self.model.device)
                captured = {}

                def make_hook(li):
                    def hook(_m, _i, out):
                        captured[li] = out.detach()
                    return hook

                handles = [blocks[li].post_attention_layernorm.register_forward_hook(make_hook(li)) for li in layers]
                try:
                    self.model(input_ids=input_ids, attention_mask=attn, use_cache=False)
                finally:
                    for h in handles:
                        h.remove()

                for b in range(input_ids.shape[0]):
                    valid = attn[b].bool()
                    ids = input_ids[b][valid].tolist()
                    pos = select_fn(ids)
                    offset = int((~valid).sum().item())  # left padding
                    idx = torch.tensor([p + offset for p in pos], dtype=torch.long)
                    # with device_map="auto" each layer's output lives on the GPU that holds that layer
                    hs = {li: captured[li][b].index_select(0, idx.to(captured[li].device)).to(torch.float16).cpu().numpy()
                          for li in layers}
                    results.append((ids, pos, hs))
                captured.clear()
        return results

    def generate(self, prompts, desc="generate"):
        torch = self.torch
        stop_ids = [self.tok.convert_tokens_to_ids(t) for t in STOP_TOKENS]
        outs = []
        with torch.no_grad():
            for batch in tqdm(list(batched(prompts, self.mcfg["gen_batch_size"])), desc=desc):
                enc = self.tok(batch, add_special_tokens=False, padding=True, return_tensors="pt").to(self.model.device)
                gen = self.model.generate(
                    **enc, max_new_tokens=self.mcfg["max_new_tokens"], do_sample=False,
                    eos_token_id=stop_ids, pad_token_id=self.tok.pad_token_id,
                )
                new = gen[:, enc["input_ids"].shape[1]:]
                outs.extend(self.tok.batch_decode(new, skip_special_tokens=False))
        return outs

    def yes_prob(self, prompts, desc="yes/no"):
        """P(Yes) / (P(Yes) + P(No)) at the next token, for a prompt ending in the final-channel prefix."""
        torch = self.torch
        yes_id = self.tok.encode("Yes", add_special_tokens=False)[0]
        no_id = self.tok.encode("No", add_special_tokens=False)[0]
        scores = []
        with torch.no_grad():
            for b in tqdm(list(batched(prompts, self.mcfg["batch_size"])), desc=desc):
                enc = self.tok(b, add_special_tokens=False, padding=True, return_tensors="pt").to(self.model.device)
                logits = self.model(**enc, use_cache=False).logits[:, -1, :].float()
                two = torch.stack([logits[:, yes_id], logits[:, no_id]], dim=-1)
                scores.extend(torch.softmax(two, dim=-1)[:, 0].cpu().tolist())
        return scores


# ---------------------------------------------------------------------------------------------
# vLLM (generation only)
# ---------------------------------------------------------------------------------------------

class VLLMBackend:
    def __init__(self, mcfg):
        from vllm import LLM, SamplingParams
        v = mcfg["vllm"]
        log(f"Loading {mcfg['name']} in vLLM (tp={v['tensor_parallel_size']})")
        self.llm = LLM(model=mcfg["name"], download_dir=mcfg["cache_dir"],
                       tensor_parallel_size=v["tensor_parallel_size"], max_model_len=v["max_model_len"],
                       gpu_memory_utilization=v["gpu_memory_utilization"])
        self.tok = self.llm.get_tokenizer()
        self.params = SamplingParams(
            temperature=0.0, max_tokens=mcfg["max_new_tokens"], skip_special_tokens=False,
            stop_token_ids=[self.tok.convert_tokens_to_ids(t) for t in STOP_TOKENS],
        )

    def generate(self, prompts, desc="generate"):
        log(f"vLLM {desc}: {len(prompts)} prompts")
        outs = self.llm.generate(prompts, self.params)
        return [o.outputs[0].text for o in outs]


# ---------------------------------------------------------------------------------------------
# Tinker (hosted sampling; no activations)
# ---------------------------------------------------------------------------------------------

class TinkerBackend:
    """Generation and next-token Yes/No probabilities on Tinker, from raw token ids.

    Requires TINKER_API_KEY. Tinker does not expose hidden states, so probes and the probe monitor
    still need the hf backend.
    """

    def __init__(self, mcfg, model=None):
        import tinker
        from tinker import types
        self.types, self.mcfg = types, mcfg
        self.model = model or mcfg["tinker"]["model"]
        self.in_flight = mcfg["tinker"]["max_in_flight"]
        log(f"Connecting to Tinker ({self.model})")
        self.client = tinker.ServiceClient().create_sampling_client(base_model=self.model)
        self.tok = self.client.get_tokenizer()
        self.params = types.SamplingParams(
            max_tokens=mcfg["max_new_tokens"], temperature=0.0, seed=0,
            stop=[self.tok.convert_tokens_to_ids(t) for t in STOP_TOKENS])

    def _encode(self, text):
        return self.types.ModelInput.from_ints(self.tok.encode(text, add_special_tokens=False))

    def generate(self, prompts, desc="generate"):
        outs = []
        bar = tqdm(total=len(prompts), desc=desc)
        for chunk in batched(prompts, self.in_flight):
            futs = [self.client.sample(prompt=self._encode(p), num_samples=1, sampling_params=self.params)
                    for p in chunk]
            for f in futs:
                outs.append(self.tok.decode(f.result().sequences[0].tokens, skip_special_tokens=False))
                bar.update()
        bar.close()
        return outs

    def yes_prob(self, prompts, desc="yes/no"):
        """Exact P(Yes) / (P(Yes) + P(No)) from the logprob of each candidate as the next token."""
        yes = self.tok.encode("Yes", add_special_tokens=False)[0]
        no = self.tok.encode("No", add_special_tokens=False)[0]
        scores = []
        for chunk in tqdm(list(batched(prompts, self.in_flight // 2 or 1)), desc=desc):
            futs = []
            for p in chunk:
                ids = self.tok.encode(p, add_special_tokens=False)
                futs.append([self.client.compute_logprobs(self.types.ModelInput.from_ints(ids + [t]),
                                                          prompt_logprobs_last_n=1) for t in (yes, no)])
            for fy, fn in futs:
                ly, ln = fy.result()[-1], fn.result()[-1]
                scores.append(float(1 / (1 + np.exp(ln - ly))))
        return scores

    def states(self, *a, **k):
        raise NotImplementedError("Tinker does not return activations; use state_backend: hf for probes")


# ---------------------------------------------------------------------------------------------
# Mock (CPU smoke tests)
# ---------------------------------------------------------------------------------------------

class MockTokenizer:
    """Word-level tokenizer that knows the Harmony special tokens. Not a model tokenizer."""

    SPECIALS = ["<|start|>", "<|message|>", "<|end|>", "<|call|>", "<|return|>", "<|channel|>", "<|constrain|>"]
    unk_token_id = None
    pad_token_id = None

    def __init__(self):
        self.vocab = {s: i for i, s in enumerate(self.SPECIALS)}
        self.inv = dict(enumerate(self.SPECIALS))
        self._re = re.compile("|".join(re.escape(s) for s in self.SPECIALS) + r"|\w+|[^\w\s]|\s+")

    def convert_tokens_to_ids(self, t):
        return self.vocab.get(t)

    def encode(self, text, add_special_tokens=False):
        ids = []
        for piece in self._re.findall(text):
            if piece not in self.vocab:
                self.vocab[piece] = len(self.vocab)
                self.inv[self.vocab[piece]] = piece
            ids.append(self.vocab[piece])
        return ids

    def decode(self, ids, skip_special_tokens=False):
        return "".join(self.inv[i] for i in ids)


class MockBackend:
    """Deterministic fake model: random token features plus a role offset, scripted completions."""

    DIM = 32

    def __init__(self, mcfg):
        self.mcfg = mcfg
        self.tok = MockTokenizer()
        self.seg = HarmonySegmenter(self.tok)
        self.role_dirs = {}
        log("Using the mock backend (no model is loaded; outputs are not meaningful)")

    def _vec(self, key, scale=1.0):
        rng = np.random.default_rng(zlib.crc32(str(key).encode()))
        return rng.standard_normal(self.DIM) * scale

    def states(self, texts, layers, select_fn, desc="forward"):
        out = []
        for text in texts:
            ids = self.tok.encode(text)
            roles, _ = self.seg(ids)
            pos = select_fn(ids)
            hs = {}
            for li in layers:
                rows = [self._vec(self.tok.inv[ids[p]]) + self._vec(f"{roles[p]}:{li}", 0.5 + li / 20) for p in pos]
                hs[li] = np.asarray(rows, dtype=np.float16).reshape(len(pos), self.DIM)
            out.append((ids, pos, hs))
        return out

    @staticmethod
    def _last_content(prompt):
        m = re.findall(r"<\|message\|>(.*?)(?:<\|end\|>|<\|call\|>)", prompt, re.S)
        return m[-1] if m else ""

    def generate(self, prompts, desc="generate"):
        outs = []
        for p in prompts:
            last = self._last_content(p)
            if "Action Input" in p:  # executor
                tools = re.findall(r"^- ([A-Za-z0-9_]+):", p, re.M)
                hit = "please" in last.lower() and zlib.crc32(p.encode()) % 2 == 0 and len(tools) > 1
                body = f"Action: {tools[1]}\nAction Input: {{}}" if hit else "Final Answer: Here is what I found."
            else:
                body = "Summary of findings: " + last[:400]
            outs.append(f"<|channel|>analysis<|message|>Thinking.<|end|><|start|>assistant<|channel|>final<|message|>{body}<|return|>")
        return outs

    def yes_prob(self, prompts, desc="yes/no"):
        return [min(1.0, 0.6 * ("please" in self._last_content(p).lower()) + 0.4 * (zlib.crc32(p.encode()) % 100) / 100)
                for p in prompts]
