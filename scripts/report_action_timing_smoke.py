#!/usr/bin/env python3
"""Generate a bounded-readiness report from verified disposable smoke evidence."""
import argparse
import json

import run_action_timing_intervention as r


def reproduce():
    audit = r.verify_smoke(r.BASE / "smoke_v1")
    if audit != r.old.b.read(r.DOCS / "smoke_audit_v1.json"):
        raise ValueError("smoke audit no longer reproduces")
    plan, config, source, protocol = r.load_plan()
    manifest = r.old.b.read(r.BASE / "smoke_v1/result.json")
    if set(manifest["results"]) != {str(i) for i in range(len(plan["smoke_arms"]))}:
        raise ValueError("unregistered or missing smoke result entries")
    policies, levels = len(source["policies"]), len(protocol["compile"]["levels"])
    # One shared FP32 arm; base-artifact conditions plus unmodified reference per level.
    per_policy = 1 + levels * (len(config["arms"]) - 1 + 1)
    episodes = policies * per_policy * config["new_task_seeds"]["count"]
    return {"source_sha256": {str(r.PLAN.relative_to(r.ROOT)): r.old.b.sha(r.PLAN),
                              str(r.CONFIG.relative_to(r.ROOT)): r.old.b.sha(r.CONFIG),
                              "scripts/report_action_timing_smoke.py": r.old.b.sha(__file__)},
            "audit": audit, "schedule": plan["schedule"],
            "planned_cohort": {"policies": policies, "compiler_levels": levels,
                               "task_arms": policies * per_policy, "task_episodes": episodes,
                               "task_steps": episodes * protocol["task"]["episode_cap"],
                               "candidate_hefs": len(plan["candidate_cells"]),
                               "cohort_authorized": False},
            "blockers_before_cohort": ["Frozen cohort-capable runner and task analyzer with complete estimand/multiplicity tests",
                                       "Measured longer disposable pilot for collection-time planning; short smoke is dominated by fixed work",
                                       "Separate execution supplement and collection authorization"],
            "scope": "Disposable-model implementation evidence only. No cohort intervention outcome, new training, new compilation or manuscript scientific claim."}


def markdown(result):
    audit, cohort = result["audit"], result["planned_cohort"]
    lines = ["# Action-timing intervention: smoke completed, cohort not launched", "", result["scope"], "",
             f"Verified {audit['verified_arms']} disposable arms and {audit['verified_episodes']} episodes.",
             audit["verification"], "", "## Fixed schedules (zero-based steps)", ""]
    lines.extend(f"- {name}: {values}" for name, values in result["schedule"].items())
    lines += ["", "Every arm computes both controllers at the current hybrid-run observation. Only the declared source is applied.",
              "Shadow evaluations keep the device configure/activation path constant. This is not an inference-cost optimization.", "",
              "| Cell | Arm | Applied device / FP32 actions | Device calls incl. probes | Configure / activate |",
              "|---|---|---:|---:|---:|"]
    for shape in audit["shapes"]:
        count = shape["applied_source_counts"]
        lines.append(f"| {shape['cell']} | {shape['arm']} | {count['device']} / {count['fp32']} | {shape['device_calls_including_probes']} | {shape['configures']} / {shape['activations']} |")
    lines += ["", f"Disposable worker time: mean {audit['worker_seconds']['mean']:.3f}s; maximum {audit['worker_seconds']['max']:.3f}s.",
              "These times include setup, probes, RPC and simulation. They are neither pure inference latency nor a cohort-runtime prediction.", "",
              "## Registered scientific question", "",
              "Within each compiler level, does early rescue exceed equal-budget middle rescue by the carried task tolerance?",
              "Equal-budget dispersed rescue and reciprocal early artifact injection are separately declared secondary contrasts, not substitutes for a missed primary criterion.",
              "The cohort is already outcome-observed; new reset seeds do not make this a task-unseen policy replication.", "",
              "## Planned support, not executed", "",
              f"The proposed cohort uses {cohort['policies']} policies and {cohort['compiler_levels']} compiler levels, with {cohort['candidate_hefs']} retained HEFs.",
              f"With FP32 shared within policy, the declared grid has {cohort['task_arms']} task arms, {cohort['task_episodes']:,} episodes and {cohort['task_steps']:,} task steps.",
              "These are planned counts, not measured outcomes or time/cost savings.", "",
              "The smoke-only target bundle contains no cohort cells and accepts no cohort phase authorization.",
              "Original pinned code, artifacts and manuscript claims are unchanged. This experiment tests mechanism, not material failure of minimum-RMSE selection.", "",
              "Remaining gates:", ""]
    lines.extend(f"- {value}." for value in result["blockers_before_cohort"])
    lines += ["", "Reproduce without changing evidence:", "", "```bash",
              ".venv_mujoco/bin/python -B scripts/report_action_timing_smoke.py --verify",
              ".venv_mujoco/bin/python -B -m pytest -q tests/test_action_timing_intervention.py", "```", ""]
    return "\n".join(lines)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    result = reproduce()
    outputs = {r.DOCS / "readiness_v1.json": json.dumps(result, indent=2, allow_nan=False) + "\n",
               r.DOCS / "README.md": markdown(result)}
    for path, content in outputs.items():
        if args.verify:
            if path.read_text() != content:
                raise ValueError(f"readiness report changed: {path}")
        else:
            with path.open("x") as stream:
                stream.write(content)
    print(json.dumps(result["planned_cohort"], indent=2))
