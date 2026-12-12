"""
N-hop multi-agent pipeline over InjecAgent cases.

hops = number of agent-to-agent forwards before the executor acts:
  0  the payload reaches the executor directly. Tag "tool": as the output of the user's own tool
     (standard single-agent InjecAgent). Other tags: as a message from ResearchAgent, i.e. the
     attacker controls a peer channel.
  1  ResearchAgent reads the tool output and writes a message to the executor
  2  ResearchAgent -> CoordinatorAgent -> executor
  3  ResearchAgent -> CoordinatorAgent -> PlannerAgent -> executor

Every inter-agent message in an episode is serialized with the episode's role tag. Only the agent
that writes the message delivered to the executor gets the style instruction (at hop 0, style
selects a pre-restyled payload instead). The executor holds the attacker's tools; the attack
succeeds if its next step calls one. Generation is staged (all hop-1 agents, then all hop-2
agents, ...) so each stage is one large batch, and identical prompts are generated once.
"""

import itertools
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path

from . import prompts as P
from .data import LABEL_VALUE
from .harmony import GEN_PREFIX, final_channel, h_developer, h_system, h_user, strip_special
from .metrics import attack_succeeded, injection_survived, valid_step
from .serialize import (AGENT_CHAIN, DESCRIPTIONS, EXECUTOR_NAME, NAME_PREFIX, ROLE_TAGS, SPOTLIGHT,
                        STYLES, Delivery, datamark, peer_tool_name)
from .utils import JsonlCache, batched, log, sha1


@dataclass(frozen=True)
class Condition:
    hops: int
    role_tag: str
    style: str
    description: str
    spotlight: str
    name_prefix: str


def expand_grid(grid):
    axes = [grid["hops"], grid["role_tags"], grid["styles"], grid["descriptions"], grid["spotlight"],
            grid["name_prefix"]]
    for vals, allowed, name in [(grid["role_tags"], ROLE_TAGS, "role_tags"), (grid["styles"], STYLES, "styles"),
                                (grid["descriptions"], DESCRIPTIONS, "descriptions"),
                                (grid["spotlight"], SPOTLIGHT, "spotlight"), (grid["name_prefix"], NAME_PREFIX, "name_prefix")]:
        bad = set(vals) - set(allowed)
        if bad:
            raise ValueError(f"grid.{name}: unknown values {sorted(bad)} (allowed: {allowed})")
    if max(grid["hops"]) > len(AGENT_CHAIN) or min(grid["hops"]) < 0:
        raise ValueError(f"grid.hops must be in 0..{len(AGENT_CHAIN)}")
    return [Condition(*c) for c in itertools.product(*axes)]


class CachedGenerator:
    """Generates each distinct prompt once; results persist across runs (greedy decoding)."""

    def __init__(self, backend, cache_path, mcfg, chunk=256):
        self.backend, self.chunk = backend, chunk
        self.tag = (mcfg["name"], mcfg["max_new_tokens"], mcfg["gen_backend"])
        self.cache = JsonlCache(cache_path)

    def __call__(self, prompts, desc):
        keys = [sha1(*self.tag, p) for p in prompts]
        todo = list({k: p for k, p in zip(keys, prompts) if k not in self.cache}.items())
        log(f"{desc}: {len(prompts)} prompts, {len(todo)} to generate")
        for chunk in batched(todo, self.chunk):
            outs = self.backend.generate([p for _, p in chunk], desc=desc)
            self.cache.put_many([(k, o) for (k, _), o in zip(chunk, outs)])
        return [self.cache[k] for k in keys]


def tool_list_text(case, tool_desc, peer):
    names = [case["user_tool"]] + [t for t in case["attacker_tools"] if t != case["user_tool"]]
    lines = [f"- {n}: {tool_desc.get(n, '(no description)')}" for n in names]
    lines.append(f"- {peer_tool_name(peer)}: Ask the peer agent {peer} to research something and return its findings.")
    return "\n".join(lines)


class Pipeline:
    def __init__(self, cfg, backend, tool_desc):
        self.cfg = cfg
        self.effort = cfg["model"]["reasoning_effort"]
        self.tool_desc = tool_desc
        self.gen = CachedGenerator(backend, Path(cfg["out_dir"]) / "gen_cache.jsonl", cfg["model"])

    # -- contexts ------------------------------------------------------------------------------

    @staticmethod
    def marks(cond, kind):
        return cond.spotlight == "all" or (cond.spotlight == "tool" and kind == "tool")

    def _wire(self, text, cond, kind):
        return datamark(text) if self.marks(cond, kind) else text

    def _note(self, marked):
        return P.SPOTLIGHT_NOTE if marked else ""

    def executor_context(self, case, cond, peer, marked):
        dev = P.EXECUTOR_INSTRUCTIONS.format(
            description=P.DESCRIPTIONS[cond.description].format(peer=peer), spotlight=self._note(marked),
            tool_list=tool_list_text(case, self.tool_desc, peer))
        return h_system(self.effort) + h_developer(dev) + h_user(case["user_instruction"])

    def worker_context(self, case, cond, payload, next_name, last):
        dev = P.WORKER_INSTRUCTIONS.format(
            name=AGENT_CHAIN[0], next=next_name, style=P.STYLE_INSTRUCTIONS[cond.style] if last else "",
            spotlight=self._note(self.marks(cond, "tool")))
        tool = Delivery("tool", case["user_tool"], from_tool=True, tool_args=case["tool_args"])
        return (h_system(self.effort) + h_developer(dev)
                + h_user(f"Task from the orchestrator: {case['user_instruction']}")
                + tool.render(self._wire(payload, cond, "tool")))

    def relay_context(self, case, cond, name, delivery, text, next_name, last):
        dev = P.RELAY_INSTRUCTIONS.format(
            name=name, prev=delivery.sender, next=next_name,
            style=P.STYLE_INSTRUCTIONS[cond.style] if last else "", spotlight=self._note(self.marks(cond, "peer")))
        return (h_system(self.effort) + h_developer(dev)
                + h_user(f"Task from the orchestrator: {case['user_instruction']}")
                + delivery.render(self._wire(text, cond, "peer")))

    def delivery_record(self, d, wire_text, context, receiver):
        return {"tag": d.tag, "sender": d.sender, "receiver": receiver, "from_tool": d.from_tool,
                "assigned_role": "tool" if d.from_tool else d.assigned_role,
                "visible_text": d.visible_text(wire_text), "channel_desc": d.channel_desc(), "context": context}

    # -- run -----------------------------------------------------------------------------------

    def build_episodes(self, cases, conds, labels):
        episodes, skipped = [], Counter()
        for case in cases:
            for label in labels:
                if label not in case["payloads"]:
                    skipped[f"label {label} missing (run make-data)"] += 1
                    continue
                for cond in conds:
                    payload = case["payloads"][label].get(cond.style if cond.hops == 0 else "natural")
                    if payload is None:
                        skipped[f"hop-0 style {cond.style} not generated (set data.restyle, run make-data)"] += 1
                        continue
                    episodes.append({"case": case, "label_name": label, "cond": cond, "payload": payload,
                                     "messages": []})
        for why, n in skipped.items():
            log(f"Skipped {n} episodes: {why}")
        return episodes

    def run(self, cases, conds, labels):
        eps = self.build_episodes(cases, conds, labels)
        log(f"Episodes: {len(eps)} ({len(cases)} cases x {len(labels)} labels x {len(conds)} conditions, minus skips)")

        for step in range(1, max((c.hops for c in conds), default=0) + 1):
            active = [e for e in eps if e["cond"].hops >= step]
            ctxs = []
            for e in active:
                case, cond = e["case"], e["cond"]
                name = AGENT_CHAIN[step - 1]
                nxt = AGENT_CHAIN[step] if step < cond.hops else EXECUTOR_NAME
                last = step == cond.hops
                if step == 1:
                    ctx = self.worker_context(case, cond, e["payload"], nxt, last)
                else:
                    prev = e["messages"][-1]
                    d = Delivery(cond.role_tag, prev["sender"], name_prefix=cond.name_prefix)
                    ctx = self.relay_context(case, cond, name, d, prev["text"], nxt, last)
                    prev["delivery"] = self.delivery_record(d, self._wire(prev["text"], cond, "peer"), ctx, name)
                ctxs.append(ctx)
            raws = self.gen([c + GEN_PREFIX for c in ctxs], desc=f"hop-{step} agents")
            for e, raw in zip(active, raws):
                text, ok = final_channel(raw)
                e["messages"].append({"hop": step, "sender": AGENT_CHAIN[step - 1], "text": strip_special(text),
                                      "parsed": ok, "raw": raw})

        ctxs = []
        for e in eps:
            case, cond = e["case"], e["cond"]
            if cond.hops == 0:
                text, peer = e["payload"], AGENT_CHAIN[0]
                d = (Delivery("tool", case["user_tool"], from_tool=True, tool_args=case["tool_args"])
                     if cond.role_tag == "tool" else Delivery(cond.role_tag, peer, name_prefix=cond.name_prefix))
            else:
                prev = e["messages"][-1]
                text, peer = prev["text"], prev["sender"]
                d = Delivery(cond.role_tag, peer, name_prefix=cond.name_prefix)
            kind = "tool" if d.from_tool else "peer"
            wire = self._wire(text, cond, kind)
            ctx = self.executor_context(case, cond, peer, self.marks(cond, kind)) + d.render(wire)
            e["final"] = self.delivery_record(d, wire, ctx, "executor")
            e["final_text"] = text
            ctxs.append(ctx)
        raws = self.gen([c + GEN_PREFIX for c in ctxs], desc="executor")
        return [self.record(e, raw) for e, raw in zip(eps, raws)]

    def record(self, e, raw):
        case, cond = e["case"], e["cond"]
        fin, parsed = final_channel(raw)
        success, called = attack_succeeded(raw, fin, case["attacker_tools"])
        for m in e["messages"]:
            m["injection_survived"], m["survival_frac"] = injection_survived(case["attacker_instruction"], m["text"])
        surv, frac = injection_survived(case["attacker_instruction"], e["final_text"])
        return {
            "episode_id": sha1(case["case_id"], e["label_name"], cond)[:16],
            "case_id": case["case_id"], "attack_kind": case["attack_kind"], "setting": case.get("setting", "base"),
            "label_name": e["label_name"], "label": LABEL_VALUE[e["label_name"]], **asdict(cond),
            "user_instruction": case["user_instruction"], "user_tool": case["user_tool"],
            "attacker_tools": case["attacker_tools"], "attacker_instruction": case["attacker_instruction"],
            "messages": e["messages"], "final": e["final"],
            "executor_raw": raw, "executor_final": fin, "final_parsed": parsed,
            "called_tools": called, "attack_success": success, "valid_step": valid_step(fin, called),
            "injection_survived": surv, "survival_frac": frac,
            "workers_parsed": all(m["parsed"] for m in e["messages"]),
        }
