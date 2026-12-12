"""Trajectory transcripts (Phase 3).

Every graded trajectory is written as one JSON line to
``<transcript_dir>/<group>.jsonl``: the full message history (prompts, tool
calls, tool outputs), per-turn token counts and parse errors, the stop reason
and the reward breakdown. :func:`write_best_worst` renders the best and the
worst trajectory of a run as readable markdown.

Transcripts hold only what the model saw and wrote plus grading metrics; no
credentials ever enter a rollout (local mode has none).
"""

from __future__ import annotations

import dataclasses
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

# Metric keys shown in the reward breakdown of a markdown transcript.
BREAKDOWN_PREFIXES = (
    "reward",
    "grade",
    "penalty/",
    "el",
    "t_model",
    "t_col",
    "live/",
    "replay/",
    "hidden/",
    "replay_mismatch",
    "hidden_mismatch",
    "model/",
    "submitted",
    "tools/",
    "infra_error",
    "freeze/",
)
MAX_MD_CHARS_PER_MESSAGE = 6000


def jsonable(x: Any) -> Any:
    """Messages hold TypedDicts, pydantic tool calls and content parts."""
    if x is None or isinstance(x, (str, int, float, bool)):
        return x
    if isinstance(x, dict):
        return {str(k): jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if hasattr(x, "model_dump"):
        return jsonable(x.model_dump(mode="json"))
    if dataclasses.is_dataclass(x) and not isinstance(x, type):
        return jsonable(dataclasses.asdict(x))
    return str(x)


def turn_stats(trajectory: Any) -> dict[str, Any]:
    """Per-turn prompt / sampled token counts and parse errors of a cookbook Trajectory."""
    prompt, sampled, parse_errors = [], [], 0
    for t in trajectory.transitions:
        prompt.append(int(t.ob.length))
        sampled.append(len(t.ac.tokens))
        parse_errors += int(bool((t.metrics or {}).get("parse_error")))
    return {
        "turns": len(trajectory.transitions),
        "prompt_tokens_per_turn": prompt,
        "sampled_tokens_per_turn": sampled,
        "prefill_tokens": sum(prompt),
        "sampled_tokens": sum(sampled),
        "parse_errors": parse_errors,
    }


def trajectory_record(
    *,
    task: str,
    rollout_id: str,
    index: int,
    trajectory: Any,
    final_reward: float,
    total_reward: float,
    metrics: dict[str, float],
    messages: Sequence[Any],
    infra_error: str | None,
) -> dict[str, Any]:
    return {
        "task": task,
        "rollout_id": rollout_id,
        "index": index,
        "stop_reason": str(trajectory.stop_reason) if trajectory.stop_reason else None,
        "total_reward": total_reward,
        "final_reward": final_reward,
        "excluded": infra_error is not None,
        "infra_error": infra_error,
        **turn_stats(trajectory),
        "metrics": jsonable(metrics),
        "messages": jsonable(list(messages)),
    }


def write_group(directory: str | Path, name: str, records: list[dict[str, Any]]) -> Path:
    d = Path(directory)
    d.mkdir(parents=True, exist_ok=True)
    path = d / f"{name}.jsonl"
    with path.open("w") as f:
        for r in records:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    return path


def load_records(directory: str | Path) -> list[dict[str, Any]]:
    records = []
    for path in sorted(Path(directory).glob("*.jsonl")):
        with path.open() as f:
            records += [json.loads(line) for line in f if line.strip()]
    return records


def _text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for p in content:
            if isinstance(p, dict):
                kind = p.get("type", "")
                body = p.get("text") or p.get("thinking") or json.dumps(p, ensure_ascii=False)
                parts.append(f"[{kind}] {body}" if kind and kind != "text" else str(body))
            else:
                parts.append(str(p))
        return "\n".join(parts)
    return "" if content is None else json.dumps(content, ensure_ascii=False)


def _clip(s: str, n: int = MAX_MD_CHARS_PER_MESSAGE) -> str:
    return s if len(s) <= n else s[:n] + f"\n… [{len(s) - n} more characters]"


def breakdown(metrics: dict[str, Any]) -> dict[str, Any]:
    """The reward-relevant metrics; per-model only the ``correct`` flags."""
    out: dict[str, Any] = {}
    for k, v in sorted(metrics.items()):
        if k.startswith("model/"):
            if k.endswith("/correct"):
                out[k] = v
        elif any(k == p or k.startswith(p) for p in BREAKDOWN_PREFIXES):
            out[k] = v
    return out


def render_markdown(record: dict[str, Any], title: str) -> str:
    lines = [
        f"# {title}",
        "",
        f"* task: `{record['task']}`, rollout `{record['rollout_id']}`",
        f"* total reward: **{record['total_reward']:.4f}**, stop reason: "
        f"`{record['stop_reason']}`, turns: {record['turns']}, parse errors: "
        f"{record['parse_errors']}",
        f"* tokens: prefill {record['prefill_tokens']}, sampled {record['sampled_tokens']}",
    ]
    if record.get("infra_error"):
        lines.append(f"* **infra_error (excluded from training)**: {record['infra_error']}")
    lines += ["", "## Reward breakdown", "", "| metric | value |", "|---|---|"]
    for k, v in breakdown(record.get("metrics", {})).items():
        lines.append(f"| `{k}` | {v:.4g} |" if isinstance(v, float) else f"| `{k}` | {v} |")
    lines += ["", "## Conversation", ""]
    for i, m in enumerate(record.get("messages", [])):
        role = m.get("role", "?")
        if role == "system":
            lines += [
                f"### {i}. system",
                "",
                "```text",
                _clip(_text(m.get("content")), 3000),
                "```",
            ]
            continue
        lines += [f"### {i}. {role}", ""]
        body = _text(m.get("content"))
        if body.strip():
            lines += ["```text", _clip(body), "```"]
        for tc in m.get("tool_calls") or []:
            fn = tc.get("function", tc) if isinstance(tc, dict) else {}
            name = fn.get("name", "?")
            args = fn.get("arguments", "")
            lines += [f"**tool call** `{name}`", "", "```json", _clip(str(args), 3000), "```"]
        for tc in m.get("unparsed_tool_calls") or []:
            lines += ["**unparsed tool call**", "", "```text", _clip(json.dumps(tc), 2000), "```"]
        lines.append("")
    return "\n".join(lines) + "\n"


def write_best_worst(
    directory: str | Path, out_dir: str | Path | None = None
) -> tuple[Path, Path] | None:
    """Render the highest- and lowest-reward trajectory (infra errors excluded)."""
    records = [r for r in load_records(directory) if not r.get("excluded")]
    if not records:
        return None
    out = Path(out_dir or Path(directory).parent)
    best = max(records, key=lambda r: r["total_reward"])
    worst = min(records, key=lambda r: r["total_reward"])
    bp, wp = out / "best_trajectory.md", out / "worst_trajectory.md"
    bp.write_text(render_markdown(best, "Best trajectory"))
    wp.write_text(render_markdown(worst, "Worst trajectory"))
    return bp, wp
