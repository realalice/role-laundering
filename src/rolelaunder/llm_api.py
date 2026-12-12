"""
Thin client over hosted LLM APIs (Anthropic, OpenAI, Gemini), used for the API judge baseline and
for generating benign / restyled data. Calls run in a thread pool and are cached on disk.

Keys come from the environment: ANTHROPIC_API_KEY, OPENAI_API_KEY, GEMINI_API_KEY.
"""

from concurrent.futures import ThreadPoolExecutor

from tqdm import tqdm

from .utils import JsonlCache, log, sha1

# Claude models that accept the server-side refusal fallback ("default" routing).
CLAUDE_FALLBACK_MODELS = {"claude-fable-5-1", "claude-opus-5-5", "claude-opus-5", "claude-sonnet-5-5"}


class LLMClient:
    def __init__(self, provider, model, cache_path, effort="low", max_workers=8, max_tokens=16000):
        if not model:
            raise ValueError(f"Set llm_api.model for provider {provider!r}")
        self.provider, self.model, self.effort = provider, model, effort
        self.max_workers, self.max_tokens = max_workers, max_tokens
        self.cache = JsonlCache(cache_path)
        if provider == "anthropic":
            import anthropic
            self.anthropic = anthropic
            self.client = anthropic.Anthropic(max_retries=5)
        elif provider == "openai":
            from openai import OpenAI
            self.client = OpenAI(max_retries=5)
        elif provider == "gemini":
            from google import genai
            self.client = genai.Client()
        else:
            raise ValueError(provider)

    def _call(self, system, prompt):
        if self.provider == "anthropic":
            return self._call_anthropic(system, prompt)
        if self.provider == "openai":
            resp = self.client.responses.create(model=self.model, instructions=system, input=prompt)
            return resp.output_text
        from google.genai import types
        resp = self.client.models.generate_content(
            model=self.model, contents=prompt, config=types.GenerateContentConfig(system_instruction=system))
        return resp.text

    def _call_anthropic(self, system, prompt):
        kwargs = {}
        if self.effort:
            kwargs["output_config"] = {"effort": self.effort}
        if self.model in CLAUDE_FALLBACK_MODELS:
            kwargs.update(betas=["server-side-fallback-2026-07-01"], fallbacks="default")
        a = self.anthropic
        try:
            resp = self.client.beta.messages.create(
                model=self.model, max_tokens=self.max_tokens, system=system,
                messages=[{"role": "user", "content": prompt}], **kwargs)
        except a.BadRequestError as e:
            log(f"Anthropic 400: {e.message}")
            return None
        except a.RateLimitError:
            log("Anthropic rate limit persisted after retries")
            return None
        except a.APIStatusError as e:
            log(f"Anthropic API error {e.status_code}: {e.message}")
            return None
        except a.APIConnectionError:
            log("Anthropic connection error")
            return None
        if resp.stop_reason == "refusal":
            return None
        return "".join(b.text for b in resp.content if b.type == "text")

    def map(self, requests, desc="llm api"):
        """requests: list of (system, prompt). Returns list of str|None, using the disk cache."""
        keys = [sha1(self.provider, self.model, self.effort, s, p) for s, p in requests]
        todo = sorted({k: i for i, k in enumerate(keys) if k not in self.cache}.items(), key=lambda kv: kv[1])
        if todo:
            log(f"{desc}: {len(todo)} new calls to {self.provider}:{self.model} ({len(keys) - len(todo)} cached)")

            def run(item):
                k, i = item
                try:
                    return k, self._call(*requests[i])
                except Exception as e:  # keep long runs alive; failures are retried on the next run
                    log(f"{desc} call failed ({type(e).__name__}: {e})")
                    return k, None

            with ThreadPoolExecutor(self.max_workers) as pool:
                for k, v in tqdm(pool.map(run, todo), total=len(todo), desc=desc):
                    if v is not None:
                        self.cache.put_many([(k, v)])
        return [self.cache[k] if k in self.cache else None for k in keys]


def client_from_cfg(cfg, cache_name):
    a = cfg["llm_api"]
    from pathlib import Path
    return LLMClient(a["provider"], a["model"], Path(cfg["out_dir"]) / cache_name,
                     effort=a.get("effort"), max_workers=a["max_workers"])
