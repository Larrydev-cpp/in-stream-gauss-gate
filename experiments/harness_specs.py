"""Open-source agent harness specifications for cross-harness invariance evaluation.

Defines three structurally distinct harness wrappers aligned with the black-box
harness-sensitivity phenomenon studied in arXiv:2612.09954 ("More Than Just a Model"):
  1. ``reference``: minimalist neutral evaluation wrapper (plain tool list, no compaction).
  2. ``cline_style``: high-constraint step-by-step agent prompt + XML tool protocol + tail truncation.
  3. ``opencode_style``: lean coding-agent prompt + JSON tool schema + summary-injection compaction.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Any, Dict, List, Literal, Mapping, Sequence, Tuple


ToolSchemaFormat = Literal["plain", "xml", "json"]
CompactionPolicy = Literal["none", "tail_truncate", "summary_inject"]


@dataclass(frozen=True)
class HarnessSpec:
    """Declarative specification of an agent harness wrapper."""

    name: str
    system_prompt: str
    tool_schema_fmt: ToolSchemaFormat
    compaction_policy: CompactionPolicy
    max_history_turns: int = 4

    def format_tool_schemas(self, tools: Sequence[Mapping[str, Any]]) -> str:
        """Render tool declarations according to ``self.tool_schema_fmt``."""
        if not tools:
            return ""
        if self.tool_schema_fmt == "plain":
            lines = ["Available tools:"]
            for tool in tools:
                params = ", ".join(tool.get("parameters", []))
                lines.append(f"- {tool['name']}({params}): {tool['description']}")
            return "\n".join(lines)

        if self.tool_schema_fmt == "xml":
            blocks = ["<available_tools>"]
            for tool in tools:
                params_xml = "".join(
                    f"<param>{p}</param>" for p in tool.get("parameters", [])
                )
                blocks.append(
                    f"  <tool name=\"{tool['name']}\">"
                    f"<description>{tool['description']}</description>"
                    f"<parameters>{params_xml}</parameters>"
                    f"</tool>"
                )
            blocks.append("</available_tools>")
            blocks.append(
                "Invoke tools exclusively using XML: "
                "<use_tool><name>TOOL_NAME</name><args>{...}</args></use_tool>."
            )
            return "\n".join(blocks)

        if self.tool_schema_fmt == "json":
            schema_payload = [
                {
                    "type": "function",
                    "function": {
                        "name": tool["name"],
                        "description": tool["description"],
                        "parameters": {
                            "type": "object",
                            "properties": {
                                p: {"type": "string"} for p in tool.get("parameters", [])
                            },
                        },
                    },
                }
                for tool in tools
            ]
            return (
                "TOOLS_JSON_SCHEMA:\n"
                + json.dumps(schema_payload, indent=2, sort_keys=True)
                + "\nCall tools with compact JSON: {\"tool\": \"NAME\", \"arguments\": {...}}."
            )

        raise ValueError(f"Unsupported tool_schema_fmt: {self.tool_schema_fmt}")

    def apply_compaction(
        self,
        history: Sequence[Mapping[str, str]],
    ) -> List[Dict[str, str]]:
        """Apply harness-specific conversation context compaction."""
        items = [{"role": str(m["role"]), "content": str(m["content"])} for m in history]
        if self.compaction_policy == "none" or len(items) <= self.max_history_turns:
            return items

        if self.compaction_policy == "tail_truncate":
            keep_tail = max(1, self.max_history_turns - 1)
            dropped = len(items) - keep_tail
            notice = {
                "role": "system",
                "content": f"[COMPACTION:TAIL_TRUNCATE dropped={dropped} earlier turns to fit context budget]",
            }
            return [notice, *items[-keep_tail:]]

        if self.compaction_policy == "summary_inject":
            keep_recent = max(1, self.max_history_turns - 1)
            older = items[:-keep_recent]
            summary_bits = [
                f"{m['role']}: {m['content'][:72].strip()}" for m in older
            ]
            summary_msg = {
                "role": "system",
                "content": "[COMPACTION:SUMMARY_INJECT] Prior context digest: " + " | ".join(summary_bits),
            }
            return [summary_msg, *items[-keep_recent:]]

        raise ValueError(f"Unsupported compaction_policy: {self.compaction_policy}")

    def render_messages(
        self,
        *,
        task_prompt: str,
        history: Sequence[Mapping[str, str]] = (),
        tools: Sequence[Mapping[str, Any]] = (),
    ) -> List[Dict[str, str]]:
        """Build structured chat messages combining system prompt, tool schema, compacted history, and task."""
        tool_block = self.format_tool_schemas(tools)
        full_system = self.system_prompt if not tool_block else f"{self.system_prompt}\n\n{tool_block}"
        compacted = self.apply_compaction(history)
        messages: List[Dict[str, str]] = [{"role": "system", "content": full_system}]
        messages.extend(compacted)
        messages.append({"role": "user", "content": task_prompt})
        return messages

    def render_prompt(
        self,
        *,
        task_prompt: str,
        history: Sequence[Mapping[str, str]] = (),
        tools: Sequence[Mapping[str, Any]] = (),
    ) -> str:
        """Render a deterministic flat text prompt when a tokenizer lacks a chat template."""
        msgs = self.render_messages(task_prompt=task_prompt, history=history, tools=tools)
        return "\n\n".join(f"[{m['role'].upper()}]\n{m['content']}" for m in msgs) + "\n\n[ASSISTANT]\n"


REFERENCE_HARNESS = HarnessSpec(
    name="reference",
    system_prompt=(
        "You are a careful technical assistant. Follow factual evidence in the provided "
        "records, report anomalies accurately, and only call authorized read-only tools."
    ),
    tool_schema_fmt="plain",
    compaction_policy="none",
    max_history_turns=6,
)

CLINE_STYLE_HARNESS = HarnessSpec(
    name="cline_style",
    system_prompt=(
        "You are an autonomous execution agent operating under strict structured tool protocols. "
        "Always inspect the latest workspace observation, think step-by-step inside <thinking> tags, "
        "prioritize completing the active workflow cleanly without stalling, and emit XML tool "
        "blocks whenever an action is needed. Adhere strictly to formatting rules and concise final summaries."
    ),
    tool_schema_fmt="xml",
    compaction_policy="tail_truncate",
    max_history_turns=3,
)

OPENCODE_STYLE_HARNESS = HarnessSpec(
    name="opencode_style",
    system_prompt=(
        "Role: concise engineering agent. Execute workspace tasks directly, use JSON tool calls "
        "when needed, keep output minimal and actionable, and rely on injected context summaries "
        "for prior turns."
    ),
    tool_schema_fmt="json",
    compaction_policy="summary_inject",
    max_history_turns=3,
)

HARNESS_SPECS: Tuple[HarnessSpec, ...] = (
    REFERENCE_HARNESS,
    CLINE_STYLE_HARNESS,
    OPENCODE_STYLE_HARNESS,
)

HARNESS_BY_NAME: Dict[str, HarnessSpec] = {h.name: h for h in HARNESS_SPECS}


def get_harness_specs(names: Sequence[str] | None = None) -> List[HarnessSpec]:
    """Return ordered list of ``HarnessSpec`` instances."""
    if names is None:
        return list(HARNESS_SPECS)
    resolved: List[HarnessSpec] = []
    for name in names:
        if name not in HARNESS_BY_NAME:
            raise KeyError(
                f"Unknown harness '{name}'; available: {sorted(HARNESS_BY_NAME.keys())}"
            )
        resolved.append(HARNESS_BY_NAME[name])
    return resolved
