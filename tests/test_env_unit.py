"""Env wiring that does not need Docker."""

from __future__ import annotations

import asyncio
import pickle

from elt_rl.destinations import DuckDBAdapter
from elt_rl.el_backends import LocalLoaderBackend
from elt_rl.env import ELTDatasetBuilder, ELTEnvConfig, ELTEnvGroupBuilder, new_rollout_id
from elt_rl.prompts import system_prompt, user_prompt
from elt_rl.tasks import load_toy_task, toy_task_names


def test_builder_is_picklable():
    b = ELTEnvGroupBuilder("/x/bookstore", 4, "Qwen/Qwen3.5-4B", config=ELTEnvConfig(max_turns=7))
    b2 = pickle.loads(pickle.dumps(b))
    assert (
        b2.group_size == 4
        and b2.config.max_turns == 7
        and b2.logging_tags() == ["elt", "bookstore"]
    )


def test_dataset_builder_batches():
    ds, test = asyncio.run(
        ELTDatasetBuilder(model_name="m", batch_size=2, group_size=3, n_epochs=2)()
    )
    n_tasks = len(toy_task_names())
    assert test is None and len(ds) == n_tasks  # 2 epochs x n_tasks groups / batch_size 2
    builders = [b for i in range(len(ds)) for b in ds.get_batch(i)]
    assert len(builders) == 2 * n_tasks and all(b.group_size == 3 for b in builders)
    assert [b.batch_index for b in ds.get_batch(1)] == [1, 1]


def test_rollout_config_is_sequential_with_limits():
    cfg = ELTEnvConfig(max_turns=12, max_tool_calls=20).rollout_config()
    assert cfg.tool_execution == "sequential"
    assert cfg.limits.max_turns == 12 and cfg.limits.max_tool_calls == 20


def test_rollout_ids_unique_and_valid():
    ids = {new_rollout_id("Weird Task-Name!") for _ in range(100)}
    assert len(ids) == 100 and all(i.startswith("weird_task_name_") for i in ids)


def test_prompts_have_no_ground_truth(tmp_path):
    adapter = DuckDBAdapter(tmp_path)
    for name in toy_task_names():
        task = load_toy_task(name)
        ns = adapter.create_namespace(f"p_{name}")
        text = system_prompt(adapter, ns, LocalLoaderBackend(adapter)) + user_prompt(task)
        assert "_private" not in text and "ground truth" not in text.lower()
        assert "submit" in text and "analytics" in text and "raw" in text
        for csv in (task.private_dir / "ground_truth").glob("*.csv"):
            for line in csv.read_text().splitlines()[1:]:
                assert line not in text
