"""The replay-only EL result cache (elt_rl/el_cache.py): a different EL config or
different source data never hits, and a hit equals a fresh load. No Docker."""

from __future__ import annotations

import itertools
import shutil

import duckdb
import pytest
import yaml

from elt_rl import grader, hidden_data
from elt_rl.el_backends.base import ELConfigError
from elt_rl.el_backends.local_loader import LocalLoaderBackend, parse_el_config
from elt_rl.el_cache import ELResultCache
from elt_rl.tasks import load_toy_task

TASK = "bookstore"


def el_config(streams: list[tuple[str, str, str]]) -> str:
    keys = ("source", "destination_table", "sync_mode")
    return yaml.safe_dump({"streams": [dict(zip(keys, s, strict=True)) for s in streams]})


@pytest.fixture
def task():
    return load_toy_task(TASK)


@pytest.fixture
def names(task) -> list[str]:
    return [t.name for t in task.source_tables]


@pytest.fixture
def gold(names) -> list[tuple[str, str, str]]:
    return [(n, n, "overwrite") for n in names]


@pytest.fixture
def cache(tmp_path) -> ELResultCache:
    return ELResultCache(tmp_path / "cache")


@pytest.fixture
def backend(adapter) -> LocalLoaderBackend:
    return LocalLoaderBackend(adapter)


_ids = itertools.count()


def replay(backend, task, text, cache) -> tuple[bool, dict]:
    """One replay load into a fresh namespace: (cache hit, raw zone fingerprints)."""
    ns = backend.adapter.create_namespace(f"r{next(_ids)}")
    hit = backend.replay_sync(task, ns, text, cache)
    tables = backend.adapter.list_tables(ns, ns.raw_schema)
    return hit, {t: backend.adapter.table_fingerprint(ns, ns.raw_schema, t) for t in tables}


def variants(gold: list[tuple[str, str, str]]) -> dict[str, list[tuple[str, str, str]]]:
    """Configs that each differ from the gold one in exactly one way."""
    (src, dest, mode), rest = gold[0], gold[1:]
    (src2, dest2, mode2), rest2 = gold[1], [s for i, s in enumerate(gold) if i != 1]
    return {
        "a stream missing": rest,
        "sync mode": [(src, dest, "append"), *rest],
        "destination name": [(src, dest + "_x", mode), *rest],
        "destination case": [(src, dest.upper(), mode), *rest],
        "sources swapped": [(src2, dest, mode), (src, dest2, mode2), *rest2[1:]],
        "extra copy of a source": [*gold, (src, dest + "_2", mode)],
    }


def test_identical_config_hits_and_equals_a_fresh_load(backend, task, gold, cache):
    text = el_config(gold)
    miss, loaded = replay(backend, task, text, cache)
    hit, restored = replay(backend, task, text, cache)
    assert (miss, hit) == (False, True)
    assert restored == loaded == replay(backend, task, text, None)[1]
    assert {t: f.rows for t, f in restored.items()} == {
        t: f.rows for t, f in backend.expected_fingerprints(task).items()
    }


def test_stream_order_and_formatting_do_not_matter(backend, task, gold, cache):
    replay(backend, task, el_config(gold), cache)
    reordered = "# a comment\n" + el_config(list(reversed(gold)))
    assert replay(backend, task, reordered, cache)[0]


def test_a_different_config_never_hits(backend, task, gold, cache):
    """Every variant is primed in turn; none may hit another one's entry."""
    configs = {"gold": gold, **variants(gold)}
    for name, streams in configs.items():
        hit, restored = replay(backend, task, el_config(streams), cache)
        assert not hit, name
        assert restored == replay(backend, task, el_config(streams), None)[1], name
    assert len(cache) == len(configs)


def test_keys_are_equal_exactly_when_the_streams_are(backend, task, names):
    """Exhaustive over small configs of two sources: source set, destination and mode."""
    options = [
        [None, *[(n, d, m) for d in (n, n + "_x") for m in ("overwrite", "append")]]
        for n in names[:2]
    ]
    keys = {}
    for combo in itertools.product(*options):
        streams = [s for s in combo if s]
        if streams:
            parsed = parse_el_config(el_config(streams), task)
            keys[tuple(sorted(tuple(s.values()) for s in parsed))] = backend.replay_cache_key(
                task, el_config(streams)
            )
    assert len(keys) == 24
    assert len(set(keys.values())) == len(keys)


def test_different_source_data_never_hits(backend, task, gold, cache, tmp_path):
    text = el_config(gold)
    replay(backend, task, text, cache)
    hidden = hidden_data.hidden_variant(task, tmp_path / "hidden").task
    assert backend.replay_cache_key(hidden, text) != backend.replay_cache_key(task, text)
    hit, restored = replay(backend, hidden, text, cache)
    assert not hit
    assert restored == replay(backend, hidden, text, None)[1]
    # One changed byte in one source file of a copy of the sources.
    shutil.copytree(task.source_data_dir, tmp_path / "copy" / "source_data")
    changed = task.with_source_root(tmp_path / "copy")
    assert replay(backend, changed, text, cache)[0], "same bytes elsewhere: same load"
    path = changed.source_file(changed.source_tables[0])
    assert path.is_relative_to(tmp_path.resolve()), "never edit the repository's data"
    path.write_bytes(path.read_bytes() + b"\n")
    assert not replay(backend, changed, text, cache)[0]


def test_loader_environment_is_part_of_the_key(backend, task, gold, monkeypatch):
    before = backend.replay_cache_key(task, el_config(gold))
    monkeypatch.setattr(duckdb, "__version__", "0.0.0")
    assert backend.replay_cache_key(task, el_config(gold)) != before


def test_only_the_grader_fills_the_cache(backend, task, gold, cache):
    text = el_config(gold)
    ns = backend.adapter.create_namespace("live")
    backend.sync(task, ns, text)  # the agent's run_sync path
    assert len(cache) == 0
    assert not replay(backend, task, text, cache)[0]


def test_no_restore_into_a_loaded_raw_zone(backend, task, gold, cache):
    appending = el_config([(s, d, "append") for s, d, _ in gold])
    replay(backend, task, appending, cache)
    ns = backend.adapter.create_namespace("loaded")
    backend.sync(task, ns, appending)
    assert not backend.replay_sync(task, ns, appending, cache)
    expected = backend.expected_fingerprints(task)
    for table, fp in expected.items():
        assert backend.adapter.row_count(ns, ns.raw_schema, table) == 2 * fp.rows


def test_tampered_or_planted_files_are_not_used(backend, task, gold, cache):
    text = el_config(gold)
    key = backend.replay_cache_key(task, text)
    (cache.root / f"{key}.duckdb").write_bytes(b"planted")
    assert cache.lookup(key) is None, "a file is not an entry"
    replay(backend, task, text, cache)
    path = cache.lookup(key)
    path.chmod(0o600)
    path.write_bytes(b"tampered")
    assert cache.lookup(key) is None
    assert not replay(backend, task, text, cache)[0]


def test_invalid_config_fails_the_same_way_and_is_not_cached(backend, task, cache):
    for text in ("streams: []", el_config([("nope", "nope", "overwrite")])):
        with pytest.raises(ELConfigError):
            replay(backend, task, text, cache)
    assert len(cache) == 0


def test_a_live_grade_of_zero_cannot_be_raised_by_a_replay():
    """Why skipping replays is exact: ``combine`` only removes credit."""
    weights = grader.RewardWeights()
    flags = [False, True]

    def result(el: bool, model: bool, column: bool) -> grader.GradeResult:
        m = grader.ModelResult(
            name="m", exists=True, correct=model, row_count_match=model, columns={"c": column}
        )
        return grader.GradeResult(reward=0.0, metrics={}, el_tables={"t": el}, models={"m": m})

    zero = result(False, False, False)
    for replay_flags in itertools.product(flags, repeat=3):
        combined = grader.combine(zero, {"replay": result(*replay_flags)}, weights)
        assert combined.reward == 0.0
