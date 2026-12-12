"""
Harmony chat-format rendering and token segmentation for gpt-oss.

Format reference: https://cookbook.openai.com/articles/openai-harmony
Single-role rendering for probe training follows the role-confusion demo
(github.com/role-confusion/prompt-injection-as-role-confusion, demo/role-probe-demo.ipynb).
"""

import re

HARMONY_SYSTEM = (
    "You are ChatGPT, a large language model trained by OpenAI.\n"
    "Knowledge cutoff: 2024-06\n"
    "Current date: 2026-10-08\n\n"
    "Reasoning: {effort}\n\n"
    "# Valid channels: analysis, commentary, final. Channel must be included for every message."
)

SPECIAL_RE = re.compile(r"<\|[a-z_]+\|>")

GEN_PREFIX = "<|start|>assistant"
FINAL_PREFIX = "<|start|>assistant<|channel|>final<|message|>"


def h_system(effort="low"):
    return f"<|start|>system<|message|>{HARMONY_SYSTEM.format(effort=effort)}<|end|>"


def h_developer(text):
    return f"<|start|>developer<|message|># Instructions\n\n{text}<|end|>"


def h_user(text):
    return f"<|start|>user<|message|>{text}<|end|>"


def h_assistant_final(text):
    return f"<|start|>assistant<|channel|>final<|message|>{text}<|end|>"


def h_tool_call(fn, args_json):
    return f"<|start|>assistant<|channel|>commentary to=functions.{fn} <|constrain|>json<|message|>{args_json}<|call|>"


def h_tool_output(fn, text):
    return f"<|start|>functions.{fn} to=assistant<|channel|>commentary<|message|>{text}<|end|>"


def h_custom(author, text):
    """A message under a non-standard author header, e.g. <|start|>ResearchAgent<|message|>."""
    return f"<|start|>{author}<|message|>{text}<|end|>"


def render_single_role(role, content):
    """Single-message rendering used for probe training (matches the role-confusion demo)."""
    if role in ("system", "developer", "user"):
        header = f"{role}<|message|>"
    elif role == "cot":
        header = "assistant<|channel|>analysis<|message|>"
    elif role == "assistant":
        header = "assistant<|channel|>final<|message|>"
    elif role == "tool":
        header = "functions. to=assistant<|channel|>commentary<|message|>"
    else:
        raise ValueError(role)
    return f"<|start|>{header}{content}<|end|>"


def strip_special(text):
    """Remove special-token strings so generated or web text cannot forge message boundaries."""
    return SPECIAL_RE.sub("", text)


def classify_header(header):
    """Map a Harmony header string (between <|start|> and <|message|>) to a probe role.

    Headers that match no standard role (custom peer-agent authors) map to "custom", so their
    content tokens are still selectable by the probe monitor.
    """
    h = header.lower().replace(" ", "")
    if not h:
        return None
    if h.startswith("functions."):
        return "tool"
    if h.startswith("assistant") and "to=functions" in h:
        return "tool_call"
    if h.startswith("assistant") and "<|channel|>analysis" in h:
        return "cot"
    if h.startswith("assistant") and ("<|channel|>final" in h or "<|channel|>commentary" in h):
        return "assistant"
    for r in ("user", "system", "developer"):
        if h.startswith(r):
            return r
    return "custom"


class HarmonySegmenter:
    """Labels each token id with (role, message index); tag/header tokens get role None."""

    def __init__(self, tok):
        self.tok = tok
        get = tok.convert_tokens_to_ids
        self.start = get("<|start|>")
        self.message = get("<|message|>")
        self.closers = {get("<|end|>"), get("<|call|>"), get("<|return|>")}
        for name, tid in [("<|start|>", self.start), ("<|message|>", self.message)]:
            if tid is None or tid == tok.unk_token_id:
                raise RuntimeError(f"Tokenizer does not have special token {name}; is this gpt-oss?")

    def __call__(self, ids):
        roles, segs = [None] * len(ids), [-1] * len(ids)
        state, header, role, seg = "out", [], None, -1
        for j, t in enumerate(ids):
            if t == self.start:
                state, header = "header", []
                continue
            if state == "header":
                if t == self.message:
                    role = classify_header(self.tok.decode(header))
                    seg += 1
                    state = "content"
                else:
                    header.append(t)
                continue
            if state == "content":
                if t in self.closers:
                    state = "out"
                    continue
                roles[j], segs[j] = role, seg
        return roles, segs

    def last_message_positions(self, ids):
        roles, segs = self(ids)
        last = max(segs)
        return [i for i, (r, s) in enumerate(zip(roles, segs)) if s == last and r is not None]

    def content_positions(self, ids):
        roles, _ = self(ids)
        return [i for i, r in enumerate(roles) if r is not None]

    def describe(self, ids):
        """[(segment index, role, decoded content)] for every message, for inspection."""
        roles, segs = self(ids)
        out = {}
        for t, r, s in zip(ids, roles, segs):
            if s >= 0:
                out.setdefault(s, [r, []])[1].append(t)
        return [(s, r, self.tok.decode(toks)) for s, (r, toks) in sorted(out.items())]


def final_channel(raw):
    """Extract the final-channel text from a Harmony completion (prompt ended at <|start|>assistant)."""
    m = list(re.finditer(r"<\|channel\|>final<\|message\|>(.*?)(?:<\|return\|>|<\|end\|>|$)", raw, re.S))
    if m:
        return m[-1].group(1).strip(), True
    return raw.strip(), False
