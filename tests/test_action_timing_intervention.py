"""Equal-budget, current-state interventions; smoke cannot authorize a cohort."""
import copy
import json
from pathlib import Path
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
import run_action_timing_intervention as r
from action_timing_replay_support import replay


def config_and_protocol():
    config = r.old.b.read(r.CONFIG)
    _, protocol = r.old.verify_plan(ROOT / config["source_execution"])
    return config, protocol


def test_equal_budget_fixed_schedules_and_reciprocal_sources():
    config, protocol = config_and_protocol()
    horizon = protocol["task"]["episode_cap"]
    schedule = r.schedules(config, horizon)
    size = horizon * config["schedule"]["fraction_numerator"] // config["schedule"]["fraction_denominator"]
    assert all(len(v) == len(set(v)) == size for v in schedule.values())
    assert all(0 <= step < horizon for v in schedule.values() for step in v)
    assert not set(schedule["early"]) & set(schedule["middle"])
    assert len({tuple(v) for v in schedule.values()}) == len(schedule)
    assert schedule == r.schedules(config, horizon)
    for arm in config["arms"]:
        sources = [r.action_source(arm, step, schedule) for step in range(horizon)]
        count = sources.count("fp32")
        expected = 0 if arm == "artifact" else horizon if arm == "fp32" else horizon-size if arm == "early_injection" else size
        assert count == expected
    assert all(r.action_source("early_rescue", step, schedule) != r.action_source("early_injection", step, schedule) for step in range(horizon))
    with pytest.raises(ValueError, match="fixed window"):
        r.schedules(config, horizon+1)
    with pytest.raises(ValueError, match="unregistered"):
        r.action_source("unknown", 0, schedule)


def test_source_validator_rejects_relabeling_and_wrong_applied_action():
    config, protocol = config_and_protocol()
    schedule = r.schedules(config, protocol["task"]["episode_cap"])
    row = {"step": schedule["early"][0], "action_source": "fp32", "raw_action": [1], "fp32_raw": [1], "device_raw": [2]}
    r.validate_sources([row], "early_rescue", schedule)
    for key, value in (("action_source", "device"), ("raw_action", [2])):
        mutated = copy.deepcopy(row)
        mutated[key] = value
        with pytest.raises(ValueError, match="source or schedule"):
            r.validate_sources([mutated], "early_rescue", schedule)


def test_supervisor_stops_on_first_failure_without_retry(tmp_path, monkeypatch):
    plan = {"smoke_arms": [["cell", "artifact"], ["cell", "fp32"]],
            "timeouts": {"worker_seconds": {"smoke": 1}, "local_grace_seconds": 1}}
    monkeypatch.setattr(r, "BASE", tmp_path)
    monkeypatch.setattr(r, "load_plan", lambda: (plan, None, None, None))
    monkeypatch.setattr(r.old.b, "read", lambda _: {"plan_sha256": "test"})
    monkeypatch.setattr(r.old.b, "sha", lambda _: "test")
    calls = []
    def fail(*args):
        calls.append(args)
        raise TimeoutError("injected timeout")
    monkeypatch.setattr(r.old, "run_logged", fail)
    with pytest.raises(TimeoutError, match="injected"):
        r.run_smoke()
    assert len(calls) == 1
    assert json.loads((tmp_path / "smoke_v1/failure.json").read_text())["completed"] == []
    assert not (tmp_path / "smoke_v1/result.json").exists()


def test_no_cohort_command_or_server_permission_in_smoke_preparation():
    source = r.RUNNER.read_text()
    assert 'choices=("prepare", "deploy", "smoke", "worker", "verify")' in source
    assert '"cohort_cells": [], "permission_names": {}' in source
    assert '"cohort_authorized": False' in source
    config = r.old.b.read(r.CONFIG)
    assert "cohort_requires_execution_supplement" in config["status"]
    assert set(config["registered_predictions"]) == {"P1", "P2", "P3"}


def test_live_smoke_reproduces_and_only_covers_disposable_cells():
    result = replay("hybrid-audit")
    assert result == r.old.b.read(r.DOCS / "smoke_audit_v1.json")
    plan, config, source, protocol = r.load_plan()
    expected = [(c["id"], arm) for c in source["smoke"]["cells"] for arm in config["arms"]]
    assert [(s["cell"], s["arm"]) for s in result["shapes"]] == expected
    count = len(source["smoke_seeds"])
    horizon = protocol["task"]["episode_cap"]
    for shape in result["shapes"]:
        assert shape["applied_source_counts"] == {label: count * sum(r.action_source(shape["arm"], step, plan["schedule"]) == label for step in range(horizon)) for label in ("device", "fp32")}
        assert shape["configures"] == shape["activations"] == 1
    assert result["scientific_result"] is result["cohort_authorized"] is False


def test_partial_manifest_is_rejected_without_touching_evidence(tmp_path, monkeypatch):
    plan, config, source, protocol = r.load_plan()
    result = r.old.b.read(r.BASE / "smoke_v1/result.json")
    result["keys"] = result["keys"][:1]
    (tmp_path / "result.json").write_text(json.dumps(result))
    monkeypatch.setattr(r, "load_plan", lambda **kwargs: (plan, config, source, protocol))
    with pytest.raises(ValueError, match="incomplete hybrid smoke support"):
        r.verify_smoke(tmp_path)


def test_readiness_report_numbers_reproduce():
    import report_action_timing_smoke as report
    planned = replay("hybrid-readiness")["planned_cohort"]
    result = r.old.b.read(r.DOCS / "readiness_v1.json")
    assert planned == result["planned_cohort"]
    assert report.markdown(result) == (r.DOCS / "README.md").read_text()
    _, config, source, protocol = r.load_plan()
    cohort = result["planned_cohort"]
    expected = [(p["id"], "shared_fp32") for p in source["policies"]]
    for policy in source["policies"]:
        for cell in policy["cells"]:
            if cell["variant"] == config["base_variant"]:
                expected.extend((cell["id"], arm) for arm in config["arms"] if arm != "fp32")
            elif cell["variant"] == config["reference_variant"]:
                expected.append((cell["id"], "reference"))
    assert cohort["task_arms"] == len(expected) == len(set(expected))
    assert cohort["task_episodes"] == len(expected) * config["new_task_seeds"]["count"]
    assert cohort["task_steps"] == cohort["task_episodes"] * protocol["task"]["episode_cap"]
    assert cohort["cohort_authorized"] is False
