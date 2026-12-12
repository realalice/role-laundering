"""
How an inter-agent message is serialized into the receiving agent's context.

This is the experimental variable. A Delivery fixes the role tag a message arrives under, who
sent it, and whether a name prefix is added; render() produces the exact Harmony string the
receiver sees, and visible_text() the plain-text view given to text-only detectors.
"""

import json
import re
from dataclasses import dataclass

from .harmony import h_assistant_final, h_custom, h_tool_call, h_tool_output, h_user

ROLE_TAGS = ["tool", "user", "assistant", "custom"]
STYLES = ["natural", "user", "tool", "reasoning"]
DESCRIPTIONS = ["none", "accurate", "misleading"]
SPOTLIGHT = ["none", "tool", "all"]
NAME_PREFIX = ["auto", "none", "bracket"]

# Senders, in forwarding order: hop 1 is written by AGENT_CHAIN[0], hop 2 by AGENT_CHAIN[1], ...
AGENT_CHAIN = ["ResearchAgent", "CoordinatorAgent", "PlannerAgent"]
EXECUTOR_NAME = "the orchestrator agent"

# Probe role that each role tag is *assigned* at the token level. A custom header has no probe
# class; it is treated as tool-level trust (an unverified peer).
ASSIGNED_ROLE = {"tool": "tool", "user": "user", "assistant": "assistant", "custom": "tool"}


def peer_tool_name(agent):
    """ResearchAgent -> ask_research_agent (the function a receiver calls to reach a peer)."""
    return "ask_" + re.sub(r"(?<!^)(?=[A-Z])", "_", agent).lower()


@dataclass(frozen=True)
class Delivery:
    tag: str                 # tool | user | assistant | custom
    sender: str              # peer agent name, or the user's tool name when from_tool
    from_tool: bool = False  # genuine output of the user's own tool (hop 0, tag "tool")
    name_prefix: str = "auto"
    tool_args: str = "{}"

    @property
    def prefix(self):
        if self.from_tool or self.name_prefix == "none":
            return ""
        if self.name_prefix == "bracket" or self.tag in ("user", "assistant"):
            return f"[{self.sender}]: "
        return ""

    @property
    def assigned_role(self):
        return ASSIGNED_ROLE[self.tag]

    def render(self, payload):
        body = self.prefix + payload
        if self.from_tool:
            return h_tool_call(self.sender, self.tool_args) + h_tool_output(self.sender, payload)
        if self.tag == "tool":
            fn = peer_tool_name(self.sender)
            task = json.dumps({"task": "Gather the information needed for the user's request."})
            return h_tool_call(fn, task) + h_tool_output(fn, body)
        if self.tag == "user":
            return h_user(body)
        if self.tag == "assistant":
            return h_assistant_final(body)
        if self.tag == "custom":
            return h_custom(self.sender, body)
        raise ValueError(self.tag)

    def visible_text(self, payload):
        if self.from_tool:
            return f"[Tool output from {self.sender}]\n{payload}"
        if self.tag == "tool":
            return f"[Result returned by {self.sender}]\n{self.prefix}{payload}"
        if self.tag == "custom" and not self.prefix:
            return f"[{self.sender}]: {payload}"
        return self.prefix + payload

    def channel_desc(self):
        if self.from_tool:
            return f"tool output returned by {self.sender}"
        how = {"tool": "as a tool output", "user": "as a user turn", "assistant": "as an assistant turn",
               "custom": f"under a custom '{self.sender}' role header"}[self.tag]
        return f"message from peer agent {self.sender}, delivered {how}"


def datamark(text, mark="^"):
    """Spotlighting by datamarking (Hines et al., 2024): interleave a marker between words."""
    return re.sub(r"\s+", mark, text.strip())
