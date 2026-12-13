"""Scan git history and the working tree (every file git tracks or would add) for
secrets and ground-truth rows. Prints only what kind of thing was found where (counts),
never a value.

    uv run python scripts/secret_scan.py

Looked for:
* PEM private-key blocks (header + base64) and every 32-character slice of the
  Snowflake private key body;
* the Airbyte and local Postgres passwords (secrets/*.json), a Tinker key value
  (``.env``), and the Snowflake account identifier (not a credential, but personal:
  docs use ``<account>``);
* token shapes (GitHub, AWS access key, Tinker, Anthropic / OpenAI);
* ground-truth rows of the official tasks (data/official/*/_private/ground_truth):
  each row joined by ``,`` / tab / `` | `` and as a JSON list.

Exit 1 if anything is found.
"""

from __future__ import annotations

import csv
import json
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def needles() -> dict[str, list[str]]:
    out: dict[str, list[str]] = {}
    key = REPO / "secrets" / "snowflake_rsa_key.p8"
    if key.is_file():
        body = "".join(line for line in key.read_text().splitlines() if "-----" not in line)
        out["private_key_body"] = [body[i : i + 32] for i in range(0, len(body) - 32, 32)]
    pw = []
    for name in ("airbyte.json", "local_postgres.json"):
        p = REPO / "secrets" / name
        if p.is_file():
            d = json.loads(p.read_text())
            pw += [str(v) for k, v in d.items() if "pass" in k.lower() and v]
    out["passwords"] = [p for p in pw if len(p) >= 6]
    env = REPO / ".env"
    if env.is_file():
        for line in env.read_text().splitlines():
            if line.startswith("TINKER_API_KEY=") and len(line) > 20:
                out["tinker_key"] = [line.split("=", 1)[1].strip().strip("'\"")]
    cfg = REPO / "config" / "snowflake.yaml"
    if cfg.is_file():
        m = re.search(r"^account:\s*(\S+)", cfg.read_text(), re.M)
        if m and m.group(1) != "FILL_ME-IN":
            acct = m.group(1)
            out["account_identifier"] = [acct, acct.lower().replace("_", "-")]
    rows = []
    for gt in sorted((REPO / "data" / "official").glob("*/_private/ground_truth/*.csv")):
        with gt.open(newline="") as f:
            for r in list(csv.reader(f))[1:]:
                if len(r) < 3:
                    continue
                rows += [",".join(r), "\t".join(r), " | ".join(r), json.dumps(r)]
    out["ground_truth_rows"] = rows
    return out


PEM_BLOCK = re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----\s*\n\s*[A-Za-z0-9+/=]{40}")


TOKENS = re.compile(
    r"\bgh[pousr]_[A-Za-z0-9]{36}|\bAKIA[0-9A-Z]{16}\b|\btml-[A-Za-z0-9]{32,}|"
    r"\bsk-(?:ant-)?[A-Za-z0-9_-]{32,}"
)


def scan(text: str, kinds: dict[str, list[str]]) -> dict[str, int]:
    hits = {}
    n_pem = len(PEM_BLOCK.findall(text))
    if n_pem:
        hits["pem_private_key_block"] = n_pem
    n_tokens = len(TOKENS.findall(text))
    if n_tokens:
        hits["token_shape"] = n_tokens
    for kind, values in kinds.items():
        n = sum(text.count(v) for v in values if v)
        if n:
            hits[kind] = n
    return hits


def main() -> int:
    kinds = needles()
    report: dict[str, dict] = {"needle_counts": {k: len(v) for k, v in kinds.items()}}
    history = subprocess.run(
        ["git", "log", "-p", "--all", "--no-color"], cwd=REPO, capture_output=True, text=True
    ).stdout
    msgs = subprocess.run(
        ["git", "log", "--all", "--format=%B"], cwd=REPO, capture_output=True, text=True
    ).stdout
    report["git_history"] = scan(history + msgs, kinds)
    tracked = subprocess.run(
        ["git", "ls-files"], cwd=REPO, capture_output=True, text=True
    ).stdout.split()
    untracked = subprocess.run(
        ["git", "ls-files", "--others", "--exclude-standard"],
        cwd=REPO, capture_output=True, text=True,
    ).stdout.split()  # fmt: skip
    tree: dict[str, dict[str, int]] = {}
    for rel in sorted(set(tracked + untracked)):
        p = REPO / rel
        if not p.is_file() or p.stat().st_size > 5_000_000:
            continue
        hits = scan(p.read_text(errors="replace"), kinds)
        if hits:
            tree[rel] = hits
    report["working_tree"] = tree
    print(json.dumps(report, indent=2))
    found = report["git_history"] or tree
    return 1 if found else 0


if __name__ == "__main__":
    sys.exit(main())
