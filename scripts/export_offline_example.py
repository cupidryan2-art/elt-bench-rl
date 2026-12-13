"""Copy a small, sanitized subset of an offline (fake-Tinker) run into the repo.

    uv run python scripts/export_offline_example.py \
        runs/offline_rl_test docs/examples/offline_rl_step

(``make rl-offline-example`` runs ``make rl-offline`` and then this.) Copies the
report, the cookbook's metrics, health metrics, the checkpoint record, the fake
service's call log, the best / worst trajectory and the warmup group's
transcripts, replaces absolute paths with repo-relative ones, refuses to write
anything that contains the Tinker key, and writes a README with the numbers.
"""

from __future__ import annotations

import json
import shutil
import statistics
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO))

from elt_rl.fake_tinker import MARKER_RE  # noqa: E402
from elt_rl.tinker_setup import KEY_NAME, _parse_env_file  # noqa: E402
from elt_rl.transcripts import load_records  # noqa: E402

FILES = (
    "metrics.jsonl",
    "health.jsonl",
    "checkpoints.jsonl",
    "fake_tinker_calls.json",
    "best_trajectory.md",
    "worst_trajectory.md",
)


def sanitize(text: str) -> str:
    return text.replace(str(REPO) + "/", "").replace(str(REPO), ".").replace(str(Path.home()), "~")


def policy_rewards(src_dir: Path) -> dict[str, dict[str, tuple[float, int]]]:
    """task -> policy -> (total reward, turns), from each trajectory's first marker."""
    out: dict[str, dict[str, tuple[float, int]]] = {}
    for rec in load_records(src_dir / "transcripts"):
        text = " ".join(str(m.get("content")) for m in rec["messages"] if m["role"] == "assistant")
        m = MARKER_RE.search(text)
        if m:
            out.setdefault(rec["task"], {})[m[2]] = (rec["total_reward"], rec["turns"])
    return out


def readme(report: dict, calls: dict, src_dir: Path) -> str:
    step = report["steps"][0]
    cfg = report["config"]
    lines = [
        "# Example run: one RL step against a FAKE Tinker service",
        "",
        "**These are offline results from `make rl-offline`, not from the Tinker service.**",
        "Sampling returned scripted policies (gold, el_only, empty, wrong_model in every",
        "group), encoded with the real `tml_v0` renderer; `forward_backward`, `optim_step`",
        "and the checkpoint saves were recorded by the fake, and no model weights exist or",
        "changed. Everything else is real: the cookbook's `rl.train.main`, our env, Docker",
        "sandboxes, the grader and the hidden-data replays.",
        "",
        f"Model id (as configured): `{calls['lora_training_clients'][0]['base_model']}`, "
        f"LoRA rank {cfg['lora_rank']}, learning rate {cfg['learning_rate']}, "
        f"loss `{cfg['loss_fn']}`, groups_per_batch {cfg['groups_per_batch']}, "
        f"group_size {report['config']['group_size']}, wall time {report['seconds']:.0f} s.",
        "",
        "| task | rewards (group of 4) | variance | advantages (reward - group mean) |",
        "|---|---|---|---|",
    ]
    for g in step["groups"]:
        rewards = ", ".join(f"{r:.3f}" for r in g["rewards"])
        adv = ", ".join(f"{a:+.3f}" for a in g["advantages"])
        lines.append(f"| {g['tags'][-1]} | {rewards} | {g['reward_variance']:.4f} | {adv} |")
    toks = report["usage"]["tokens"]
    fb = calls["forward_backward"][0]
    lines += [
        "",
        "Reward (and turns) per scripted policy, read from the transcripts' markers:",
        "",
        "| task | gold | el_only | empty | wrong_model |",
        "|---|---|---|---|---|",
    ]
    for task, pol in policy_rewards(src_dir).items():
        cells = " | ".join(
            f"{pol[p][0]:.3f} ({pol[p][1]} turns)" if p in pol else "-"
            for p in ("gold", "el_only", "empty", "wrong_model")
        )
        lines.append(f"| {task} | {cells} |")
    all_rewards = [r for g in step["groups"] for r in g["rewards"]]
    lines += [
        "",
        f"* trajectories: {step['n_trajectories']}, non-zero advantages: "
        f"{step['n_nonzero_advantages']}, datums: {step['n_datums']}, sampled tokens with a "
        f"non-zero advantage: {step['n_tokens_with_nonzero_advantage']}",
        f"* mean reward {statistics.fmean(all_rewards):.3f}; zero-variance groups: "
        f"{step['health']['health/frac_zero_variance_groups']:.0%}; replay / hidden mismatches: "
        f"{step['health']['health/replay_mismatch_count']:.0f} / "
        f"{step['health']['health/hidden_mismatch_count']:.0f}; infra errors: "
        f"{step['health']['health/infra_error_count']:.0f}",
        f"* `forward_backward` calls: {calls['forward_backward_calls']} ({fb['n_datums']} datums, "
        f"all shapes consistent: {all(d['shapes_consistent'] for d in fb['datums'])}); "
        f"`optim_step` calls: {calls['optim_step_calls']} (Adam lr "
        f"{calls['optim_step'][0]['learning_rate']}); `save_state`: {calls['save_state']}",
        f"* checkpoint: `{report['checkpoint']['state_path']}` (a fake path)",
        f"* tokens: sampled {toks['tokens/cumulative/sampled']}, prefill "
        f"{toks['tokens/cumulative/prefill_uncached']}, trained "
        f"{toks['tokens/cumulative/trained']}; price-table cost on the free tier: "
        f"${report['usage']['estimated_usd_from_price_table']:.2f}",
        "",
        "Files: `report.json` (our report; `steps[0]` is the step record), `metrics.jsonl`",
        "(the cookbook's logged metrics, with our `health/*` keys), `health.jsonl`,",
        "`checkpoints.jsonl`, `fake_tinker_calls.json` (every call the loop made to the",
        "fake service, with per-datum shape checks), `best_trajectory.md`,",
        "`worst_trajectory.md`, `transcripts/warmup_group.jsonl` (the warmup group's 4",
        "trajectories). Each scripted reply starts with a `[[fake-tinker ...]]` marker.",
        "",
    ]
    return "\n".join(lines)


def main(src: str, dst: str) -> int:
    src_dir, dst_dir = Path(src), Path(dst)
    env = REPO / ".env"
    key = _parse_env_file(env).get(KEY_NAME) if env.is_file() else None
    report = json.loads((src_dir / "report.json").read_text())
    if not report.get("fake_tinker"):
        raise SystemExit(f"{src_dir} is not an offline (fake Tinker) run")
    report.pop("logged_metrics", None)  # same rows as metrics.jsonl
    calls = json.loads((src_dir / "fake_tinker_calls.json").read_text())
    out: dict[str, str] = {
        "report.json": json.dumps(report, indent=2),
        "README.md": readme(report, calls, src_dir),
    }
    for name in FILES:
        out[name] = (src_dir / name).read_text()
    (warmup,) = sorted((src_dir / "transcripts").glob("*_warmup_*.jsonl"))
    out["transcripts/warmup_group.jsonl"] = warmup.read_text()
    shutil.rmtree(dst_dir, ignore_errors=True)
    for name, text in out.items():
        text = sanitize(text)
        if key and key in text:
            raise SystemExit(f"refusing to write {name}: it contains the API key")
        path = dst_dir / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    total = sum(p.stat().st_size for p in dst_dir.rglob("*") if p.is_file())
    print(f"wrote {len(out)} files, {total / 1024:.0f} KiB, to {dst_dir}")
    return 0


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit(__doc__)
    sys.exit(main(sys.argv[1], sys.argv[2]))
