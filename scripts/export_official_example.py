"""Export the Phase 4B evidence bundle to docs/examples/official_trains_rollout/.

    uv run python scripts/export_official_example.py [SRC] [DST]

Reads the JSON reports of the live runs (egress discovery, Airbyte -> Snowflake
validation, gold rollout with the official evaluator, negative controls, usage
estimate) and writes sanitized copies: rollout ids, per-rollout database and
Airbyte names, the account host / identifier and absolute paths are replaced by
placeholders; ground truth is never read. Run scripts/secret_scan.py afterwards.
"""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path
from typing import Any

REPO = Path(__file__).resolve().parents[1]

FILES = {
    "b1_egress_discovery.json": "egress_discovery.json",
    "b1_egress_check.json": "egress_check.json",
    "validate_trains_snowflake.json": "airbyte_el_snowflake.json",
    "trains_gold.json": "gold_rollout.json",
    "trains_empty.json": "negative_empty.json",
    "trains_duplicate_sync.json": "negative_duplicate_sync.json",
    "usage.json": "snowflake_usage.json",
}


def _account_patterns() -> list[re.Pattern]:
    cfg = REPO / "config" / "snowflake.yaml"
    pats = []
    if cfg.is_file():
        m = re.search(r"^account:\s*(\S+)", cfg.read_text(), re.M)
        if m:
            acct = m.group(1)
            for v in {acct, acct.lower(), acct.lower().replace("_", "-")}:
                pats.append(re.compile(re.escape(v), re.I))
    return pats


ACCOUNTS = _account_patterns()
RULES = [
    (re.compile(r"\brl_[a-z0-9_]+?_[0-9a-f]{8,10}((?:_[a-z]{2})?)_"), r"rl_<rollout>\1_"),
    (re.compile(r"ELTRL_[A-Z0-9_]*[0-9A-F]{8,10}((?:_[A-Z]{2})?)\b"), r"ELTRL_<ROLLOUT>\1"),
    (re.compile(r"\b[a-z0-9_]+_[0-9a-f]{10}((?:_[a-z]{2})?)\b"), r"<rollout id>\1"),
    (re.compile(r"\b[a-z0-9_]+_val_[0-9a-f]{8}\b"), "<rollout id>"),
    (re.compile(r"elt-(?:sbx|pxy|int)-[a-z0-9-]+"), "elt-<kind>-<rollout>"),
    (re.compile(r"_[0-9a-f]{10}(?![0-9a-f])"), "_<id>"),  # truncated rollout ids
    (re.compile(re.escape(str(REPO))), "<repo>"),
    (re.compile(r"/Users/[^\s\"']+|/private/tmp/[^\s\"']+|/tmp/[^\s\"']+"), "<path>"),
    (re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}"), "<uuid>"),
    (re.compile(r"\b01[0-9a-f]{6}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}\b"), "<qid>"),
]


def sanitize_text(s: str) -> str:
    for pat in ACCOUNTS:
        s = pat.sub("<account>", s)
    for pat, rep in RULES:
        s = pat.sub(rep, s)
    return s


def sanitize(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {sanitize_text(str(k)): sanitize(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [sanitize(v) for v in obj]
    if isinstance(obj, str):
        return sanitize_text(obj)
    return obj


def main(argv: list[str]) -> int:
    src = Path(argv[1]) if len(argv) > 1 else REPO / "runs" / "phase4b"
    dst = Path(argv[2]) if len(argv) > 2 else REPO / "docs/examples/official_trains_rollout"
    dst.mkdir(parents=True, exist_ok=True)
    written = []
    for name, out in FILES.items():
        p = src / name
        if not p.is_file():
            continue
        data = json.loads(p.read_text())
        if isinstance(data, dict):
            data.pop("proxy_decisions", None)  # summarized in egress.json instead
            data.pop("terraform_tail", None)
        (dst / out).write_text(json.dumps(sanitize(data), indent=2, sort_keys=False) + "\n")
        written.append(out)
    print(json.dumps({"written": written, "to": str(dst.relative_to(REPO))}, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv))
