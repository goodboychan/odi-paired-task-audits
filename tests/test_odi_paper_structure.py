from __future__ import annotations

import json
import re
from pathlib import Path

from scripts.build_odi_headline_provenance import build_manifest, build_tex


REPO_ROOT = Path(__file__).resolve().parents[1]
MAIN = REPO_ROOT / "paper" / "odi2026" / "odi2026_draft.tex"
APPENDIX = REPO_ROOT / "paper" / "odi2026" / "odi2026_appendix.tex"
MAKEFILE = REPO_ROOT / "Makefile"
PHASE_AUDIT = (
    REPO_ROOT
    / "docs"
    / "odi2026"
    / "2026-08-13_edgetpu_phase_middle_late_audit.json"
)
POPULATED_PROVENANCE = (
    REPO_ROOT / "data" / "odi2026" / "headline_provenance_manifest.json"
)
POPULATED_PROVENANCE_TEX = (
    REPO_ROOT / "paper" / "odi2026" / "generated" / "headline_provenance_rows.tex"
)


def test_odi_uses_consistent_deployment_ontology() -> None:
    main = MAIN.read_text(encoding="utf-8")
    appendix = APPENDIX.read_text(encoding="utf-8")

    assert "toolchain--device path" in main
    assert "Calibration rules and data are separate construction inputs" in main
    assert "backend" not in main.lower()
    assert "Both toolchain--device paths for the controlled FetchReach family" in appendix
    normalized = " ".join(main.split())
    assert "Judge a compiled artifact by paired task outcomes" in normalized
    assert "this provenance gap is behaviorally consequential" in normalized
    assert (
        "holding the source policy, toolchain--device path, task, and paired "
        "starts fixed" in normalized
    )


def test_odi_qualification_is_application_specific() -> None:
    source = " ".join(MAIN.read_text(encoding="utf-8").split())

    assert "Qualification is application-specific" in source
    assert "acceptable paired-loss tolerance and any required success floor" in source
    assert "not a universal application contract" in source
    assert "do not assign a universal qualified/unqualified label" in source
    assert "\\emph{pass} if $U_R\\leq\\tau$ and $L_S\\geq\\rho$" in source
    assert "\\emph{fail} if $L_R>\\tau$ or $U_S<\\rho$" in source
    assert "otherwise \\emph{indeterminate}" in source
    assert "Under nominal marginal coverage" in source
    assert (
        "one-sided 97.5\\% bounds provide at least 95\\% joint coverage by Bonferroni"
        in source
    )
    assert "Hailo even-episodes passes" in source
    assert "phase-middle is outside the plotted range and fails both criteria" in source
    assert "family spread is a separate heterogeneity test" in source
    assert "after family inspection, shipment needs a disjoint paired block" in source
    assert "not reused marginal intervals" in source
    assert "retrospective illustrations, not prospective shipping decisions" in source
    assert "Illustrative confidence-bound classification" in source
    assert "Cartesian product of the 95\\% marginal intervals" in source


def test_odi_effective_error_uses_controller_mapping_terminology() -> None:
    source = " ".join(MAIN.read_text(encoding="utf-8").split())

    assert "post-clipping device-minus-FP32 action error" in source
    assert (
        "$\\pi_d$ and $\\pi_{\\fp}$ denote the deployed and FP32 controllers"
        in source
    )
    assert "shared observation wrapper applied to simulator state $s$" in source
    assert "device and 32-bit outputs" not in source
    assert "post-limit" not in source


def test_odi_defines_clae_calculation_without_claiming_validation() -> None:
    source = " ".join(MAIN.read_text(encoding="utf-8").split())
    appendix = " ".join(APPENDIX.read_text(encoding="utf-8").split())

    # The main text keeps CLAE's role; its formula lives in Appendix D.
    assert "Coherent closed-loop amplification energy (CLAE) propagates measured action errors" in source
    assert "It is a diagnostic, not a safety score or a qualification rule" in source
    assert r"$\Phi_{H,k+1}=A_{H-1}\cdots A_{k+1}$, $\clae=\|\sum_{k=0}^{H-1}" in appendix
    assert "$B_t$ maps post-clipping error into state perturbation" in appendix
    assert "defines and evaluates it" in source
    assert "defines and validates it" not in source


def test_odi_appendix_uses_symbolic_figure_reference() -> None:
    appendix = " ".join(APPENDIX.read_text(encoding="utf-8").split())

    assert "behind Figure~\\ref{fig:task-outcomes}A" in appendix
    assert "Figure~1A" not in appendix


def test_odi_appendix_references_link_the_entire_label() -> None:
    main = MAIN.read_text(encoding="utf-8")
    appendix = APPENDIX.read_text(encoding="utf-8")

    assert r"\newcommand{\appref}[1]{\hyperref[#1]{Appendix~\ref*{#1}}}" in main
    expected_targets = {
        "app:audit-protocol",
        "app:optimization-robustness",
        "app:secondary-calibration",
        "app:local-diagnostic",
    }
    for source in (main, appendix):
        targets = set(re.findall(r"\\appref\{([^}]+)\}", source))
        assert targets == expected_targets
        for target in targets:
            assert rf"\label{{{target}}}" in appendix
        assert r"Appendix~\ref{" not in source
        assert not re.search(r"\bAppend(?:ix|ices)\s+[A-D]\b", source)


def test_odi_separates_family_range_from_difference_in_differences() -> None:
    source = " ".join(MAIN.read_text(encoding="utf-8").split())

    assert "separate three-rule Edge TPU control gives ranges of 0.4886" in source
    assert "with 256 rows and 0.4753 [0.4261, 0.5238] with matched 64-row sets" in source
    assert "pre-specified early-minus-middle contrast changes by only $-0.0368$" in source
    assert "changes its three-rule range by only" not in source


def test_odi_scopes_factorial_and_proxy_claims() -> None:
    main = " ".join(MAIN.read_text(encoding="utf-8").split())
    appendix = " ".join(APPENDIX.read_text(encoding="utf-8").split())

    assert "neither level-0 fallback nor AdaRound budget clamping alone explains" in main
    assert "neither metric qualifies deployments" in main
    assert "effective-prefix behavior is reproducible" in main
    assert "second informed $2\\times2$ audit crosses the statistics budget" in appendix
    assert "Both level-3 arms use the full 256-row AdaRound training budget" in appendix
    assert (
        "neither automatic level-0 fallback nor a starved AdaRound stage is the sole explanation"
        in appendix
    )


def test_odi_provenance_record_uses_two_distinct_fingerprints() -> None:
    main = MAIN.read_text(encoding="utf-8")
    appendix = APPENDIX.read_text(encoding="utf-8")

    for category in ("Source", "Calibration", "Build", "Execution", "Audit", "Decision"):
        assert f"{category} &" in main
    assert "requested/effective level" in main
    assert "host accelerator" in main
    assert "toolchain-reported count" in main
    assert "behaviorally inferred subset/count or unknown" in main
    assert "Toolchain-reported and behaviorally inferred counts differ" in main
    assert "executable hash" in main
    assert "canonical action-dump hash" in main
    assert "Recommended core deployment-instance qualification record" in main
    assert "Panel agreement does not prove global functional identity" in main
    assert "numerically equivalent on the inspected parameters and\ncanonical action panel" in appendix
    assert "same\ncontroller in different files" not in appendix
    assert POPULATED_PROVENANCE.is_file()
    populated = json.loads(POPULATED_PROVENANCE.read_text(encoding="utf-8"))
    assert populated == build_manifest()
    assert POPULATED_PROVENANCE_TEX.read_text(encoding="utf-8") == build_tex(populated)
    for category in ("source", "calibration", "build", "execution", "audit", "decision"):
        assert category in populated
    assert populated["source"]["onnx_sha256"].startswith("d071bee981a6")
    assert populated["artifacts"]["even_episodes"]["executable_sha256"].startswith(
        "7a080517e650"
    )
    assert populated["artifacts"]["phase_middle"]["executable_sha256"].startswith(
        "669c02b88e29"
    )
    assert populated["artifacts"]["even_episodes"]["mean_return"] == -0.8259574391241147
    assert populated["artifacts"]["even_episodes"]["terminal_success_rate"] == 0.9619140625
    assert populated["family_result"]["best_minus_worst_mean_return_range"] == 14.419581819436747
    provenance_rows = POPULATED_PROVENANCE_TEX.read_text(encoding="utf-8")
    assert "Best mean deployment return $-0.826$" in provenance_rows
    assert "Worst mean deployment return $-15.246$" in provenance_rows
    for fingerprint in (
        "fcab24de5a47",
        "d071bee981a6",
        "17906e32feb0",
        "1c7334b2afb8",
        "7a080517e650",
        "669c02b88e29",
        "7defd206a583",
        "53f9ae24a4eb",
        "348f70af13d5",
        "4ffa92f50f81",
    ):
        assert fingerprint not in provenance_rows
    assert "Selected provenance fields for the full-budget level-3 robustness" in appendix
    assert "not a complete qualification record" in appendix
    assert "Literal digests and reset-seed values are omitted" in appendix
    assert "executable and action-dump identities\ndiffer" in appendix
    assert (
        "256 supplied/reported for statistics and AdaRound; effective count unknown"
        in provenance_rows
    )
    assert "CPU host; requested/effective level 3" in provenance_rows
    assert "HailoRT 4.20.0, Hailo-8 over PCIe" in provenance_rows
    assert "1,024 shared starts; 50 steps" in provenance_rows
    assert "Outcome-informed; no prospective shipping decision" in provenance_rows
    for artifact_field in ("executable_sha256", "canonical_hardware_action_dump_sha256"):
        assert (
            populated["artifacts"]["even_episodes"][artifact_field]
            != populated["artifacts"]["phase_middle"][artifact_field]
        )
    assert "release manifest" not in appendix
    assert "headline_provenance_manifest.json" not in appendix


def test_odi_discloses_level_zero_scope_and_interpretation() -> None:
    main = " ".join(MAIN.read_text(encoding="utf-8").split())
    appendix = " ".join(APPENDIX.read_text(encoding="utf-8").split())

    assert "The original family, cross-policy, row-order, and breadth Hailo artifacts" in main
    assert "All task-evaluated Hailo artifacts reported here" not in main
    assert "default heuristic reduced its optimization effort to level 0" in main
    assert "we did not request this setting" in main
    assert "same automatically selected level 0 for every artifact" in main
    assert "automatically selected level 0 was fixed across Hailo variants" not in main
    assert "controls explicitly request levels 1--3" in main
    assert "The gap remains 8.38--8.60 across levels 0--3" in main
    assert "forcing level 1 changes every artifact's action field" in main
    assert "action RMSE 0.09430 at level 1 versus 0.10370 at level 0" in appendix
    assert "level-1 check attenuates but retains the effect" in main
    assert "optimization-by-order interaction is $+0.2092$" in appendix
    assert "[0.1249, 0.2934], below the pre-specified 0.5-return" in appendix
    assert "Every Hailo artifact underlying a task result in this paper" not in appendix
    assert (
        "The Hailo artifacts underlying the original fixed family, cross-policy "
        "replication, row-order discovery audit, and task-breadth cases" in appendix
    )
    assert "later locked 2-by-2 task control also evaluates CPU-forced level 1" in appendix
    assert "level 0 skips Bias Correction and level 1 completes it with 64" in appendix
    assert "new 512-start block" in appendix
    assert "All four cells reproduce deterministically" in appendix
    assert "effective optimization level, build-host accelerator availability" in appendix
    assert "level-1 control is fixed-panel only" not in main
    # The learned stages were once described as GPU-only. CAL9/CAL10 disproved
    # that: an explicit level request bypasses the vendor default heuristic, so
    # fine-tuning and AdaRound run on the same CPU host. The draft must not
    # reinstate the old claim, and must still bound itself short of a GPU path.
    assert "learned fine-tuning or AdaRound stages" in main
    assert "GPU-only stages such as AdaRound or fine-tuning were not run" not in main
    assert "claims stop at CPU levels 0--1" not in main
    assert "Claims stop short of a GPU-host path" in main
    assert "the cited public guide is release 3.33.0" in main
    assert "source Hailo Archive (HAR)" in appendix
    assert "Hailo Executable Format (HEF) files" in appendix
    assert "informed, non-independent full-256 check" in main
    assert "at default-budget AdaRound level 3" in main
    assert "does not isolate Bias Correction from every level-dependent transform" in appendix
    assert "neither isolates Bias Correction" not in appendix


def test_odi_appendix_is_scoped_and_excludes_mixture_study() -> None:
    source = APPENDIX.read_text(encoding="utf-8")

    section_a = source.index(r"\section{Audit Protocol and Reproducibility}")
    section_b = source.index(
        r"\section{Optimization-Level and Calibration-Budget Robustness}"
    )
    section_c = source.index(r"\section{Secondary Calibration and Artifact Studies}")
    section_d = source.index(r"\section{Local Diagnostic Definition and Controls}")
    assert section_a < section_b < section_c < section_d
    assert "Calibration mixtures and sequential unused-policy check" not in source
    assert "80 artifacts" not in source
    assert "undocumented first-64 behavior" not in source
    assert "not exposed in the ordinary executable\nrecord" in source
    assert r"\FloatBarrier" in source[section_b:section_c]
    assert "49{,}152 episodes" in source[section_b:section_c]
    robustness = " ".join(source[section_b:section_c].split())
    assert "32 artifacts and 32{,}768 episodes" in robustness
    assert "no GPU-host path is tested" in source
    assert "every optimization-level result here is confined\nto levels 0--1" not in source


def test_odi_frames_cross_policy_result_as_middle_episode_bottleneck() -> None:
    source = " ".join(MAIN.read_text(encoding="utf-8").split())

    assert "middle underperforms early in 7/8 policies" in source
    assert "Early and fixed-random nearly tie in mean paired return (0.031)" in source
    assert "eight independently trained FetchReach SAC policy seeds" in source
    assert "policy seed is the top-level inference unit" in source
    assert "descriptively pooled success is 45.9\\% versus 99.0\\%" in source
    assert "early calibration wins" not in source


def test_odi_uses_precise_claim_count_and_statistical_wording() -> None:
    raw_source = MAIN.read_text(encoding="utf-8")
    source = " ".join(raw_source.split())
    abstract = raw_source.split(r"\begin{abstract}", 1)[1].split(
        r"\end{abstract}", 1
    )[0]

    assert "A model labeled ``INT8'' can run as quite different controllers" in source
    assert "\n\n" not in abstract.strip()
    assert (
        "Holding one policy, the Hailo-8 toolchain path, and 1,024 paired task starts fixed"
        in source
    )
    assert "yields 96.6\\% versus 21.4\\% terminal success" in source
    assert "Across 70 deployment configurations, every device-arm control step" in source
    assert "outcome-informed checks at compiler optimization levels 1--3 retain it" in source
    assert "every device-arm control step runs" in source
    assert (
        "Two controlled eight-executable families each vary only calibration "
        "sampling within a fixed toolchain--device path"
        in source
    )
    assert "A controlled 16-executable family" not in source
    assert "forcing level 1 changes every artifact's action field" in source
    assert (
        "at levels 0 and 1 builds given 256 rows match builds given only the first 64 "
        "in every audited action and task outcome"
        in source
    )
    assert "the compiler reports 64 calibration rows without their identities" in source
    # The six record categories live in Table 1. The abstract presents audits and provenance as
    # implications of the findings, and contract decisions as retrospective illustrations.
    assert "These findings motivate deployment-instance-specific task audits and provenance records" in source
    assert "application-contract decisions are illustrated retrospectively" in source
    assert "Our qualification protocol" not in source
    assert "\\section{Paired task audits and provenance}" in source
    assert "details the audit configurations, calibration budgets, and separation of task-start blocks" in source
    assert "records every policy, artifact" not in source
    assert "we apply the following confidence-bound decision rule retrospectively" in source
    assert "prospective end-to-end validation of the qualification workflow is not attempted here" in source
    assert "Edge TPU or Hailo-8 accelerator in simulated tasks" in source
    assert "build records can omit which states" in source
    assert "minimum provenance record" not in source
    assert "paired task outcomes for its exact deployment instance and application contract" in source
    evidence_index = source.index(
        "Holding one policy, the Hailo-8 toolchain path"
    )
    contribution_index = source.index(
        "These findings motivate deployment-instance-specific task audits"
    )
    assert evidence_index < contribution_index
    assert (
        "this provenance gap is behaviorally consequential even when the source "
        "policy and supplied calibration multiset are unchanged"
        in source
    )
    assert "a \\emph{calibration set}: a small collection of representative inputs" in source
    assert "selected optimization level 0 on a CPU-only build host" in source
    assert r"\citep{hailo8Product}" in source
    assert r"\citep{hailoDfcUserGuide333}" in source
    assert "compiled file is good enough to ship" in source
    assert "an \\emph{executable artifact}: the exact compiled file" in source
    assert "An \\emph{audit record} links this chain" in source
    assert "do not validate them as prioritization rules" in source
    assert "especially consequential in our continuous-control policies" in source
    assert "xu2026daptq,zhou2026quantwams" in source
    assert "exact provenance" not in source
    assert "tested local fidelity summaries alone" in source
    assert "The tested local proxies do not qualify deployment instances" in source
    assert "fixed FetchReach family gives TFLite 256 rows" in source
    assert "a separate probe supplies DFC all 256" in source
    # Test names stay in the main text; the procedure is in Appendix A.
    assert "Family heterogeneity is tested within each path" in source
    assert "friedman1937use,holm1979simple" in source
    assert "a paired Friedman test compares eight rules, with Holm adjustment across paths" in " ".join(
        APPENDIX.read_text(encoding="utf-8").split()
    )
    assert "Within-path calibration effects recur across independently trained policies" in source
    assert "Hailo L0 range=14.93" in source
    assert "L0 early--middle mean 8.60 [4.42, 12.51]" in source
    assert "not a universal application contract" in source
    assert "conversion/model-script hash" in source
    assert "observation/action pre/postprocessing" in source
    assert "Task/environment versions" in source
    assert "\\textbf{B:} 8 policies, 256 starts each" in source
    assert "sign-flip/sign-only $p=.0156/.0703$" in source
    assert "\\textbf{C:}" not in source
    assert (
        "exact count, identity, and order "
        "(\\appref{app:optimization-robustness})"
        in source
    )


def test_odi_resolves_apparent_edgetpu_phase_tie() -> None:
    main = " ".join(MAIN.read_text(encoding="utf-8").split())
    appendix = APPENDIX.read_text(encoding="utf-8")
    normalized_appendix = " ".join(appendix.split())
    audit = json.loads(PHASE_AUDIT.read_text(encoding="utf-8"))

    assert "Phase middle   & 0.6287 & 97.95\\%" in appendix
    assert "Phase late     & 0.6289 & 97.85\\%" in appendix
    assert "fixed 800-state action dumps differ on 492 states" in normalized_appendix
    assert audit["phase_middle"]["artifact_sha256"] != audit["phase_late"][
        "artifact_sha256"
    ]
    assert audit["phase_middle"]["action_array_sha256"] != audit["phase_late"][
        "action_array_sha256"
    ]
    assert audit["comparison"]["different_state_count"] == 492
    assert audit["comparison"]["maximum_absolute_action_difference"] == 0.1796875
    assert "two worst-return rules give the two highest success rates" in main
    assert "97.95\\% and 97.85\\%" in main
    assert "On Hailo, the same two rules give 21.39\\% and 21.97\\%" in main
    assert "either metric alone would hide part of this behavior" in main
    assert "not a causal comparison between vendors" in main


def test_odi_keeps_order_effect_sign_and_external_names_consistent() -> None:
    main = " ".join(MAIN.read_text(encoding="utf-8").split())
    appendix = APPENDIX.read_text(encoding="utf-8")

    assert "At level 0, reversal raises success from 69.9\\% to 97.1\\%" in main
    assert "improves return by 1.232 [1.075, 1.392]" in main
    assert "level-1 check attenuates but retains the effect" in main
    assert "Original-minus-reverse\nreturn is $-1.2319$" in appendix
    assert "(E15)" not in appendix
    assert "(E16)" not in appendix


def test_odi_explains_case_specific_calibration_budgets_and_units() -> None:
    main = " ".join(MAIN.read_text(encoding="utf-8").split())
    appendix = " ".join(APPENDIX.read_text(encoding="utf-8").split())

    assert "independently fixed budgets" in main
    assert "128 rows of a fixed 4,329-state panel" in appendix
    assert "FetchPush uses 4,096 rows sampled from its distillation panel" in appendix
    assert "records do not derive both counts from a common cross-task budget" in appendix
    assert "not a calibration-count comparison" in appendix
    assert "0.1606--0.1840\\,s" in appendix
    assert "0.1241--0.1265\\,s" in appendix
    assert "0.1840,s" not in appendix
    assert "0.1265,s" not in appendix


def test_odi_distinguishes_reference_artifacts_and_task_specific_conversions() -> None:
    main = " ".join(MAIN.read_text(encoding="utf-8").split())
    appendix = " ".join(APPENDIX.read_text(encoding="utf-8").split())

    assert "Separate pre-family audits add Ant, FetchPush, and FetchReach" in main
    assert "distinct construction contracts" in main
    assert "paired Edge TPU/Hailo references for Ant (320 starts)" in main
    assert "FetchPush (512), and FetchReach (512)" in main
    assert "do not estimate a vendor effect" in main
    assert "pre-family task-breadth references" in appendix
    assert "are not members of this family" in appendix
    assert r"\label{tab:supp-task-breadth}" in appendix
    assert "FetchReach & SAC & H & 512 & 1.553" in appendix
    assert (
        "Both toolchain--device paths for the controlled FetchReach family" in appendix
    )
    assert "Ant and FetchPush use task-specific observation and action shapes" in appendix
    assert "Hailo Ant/FetchPush remain at level 0" in main
    assert "prospective row-order breadth gate failed" in main
    assert "an error direction constructed to have lower CLAE at a similar magnitude" in main
    assert "does not compare naturally compiled artifacts" in main
    assert "returns 327 less on Edge TPU and 931 less on Hailo-8 than the measured compiler-error direction" in main
    assert "episode-keyed signed-permutation Ant control" in appendix
    assert (
        "Qualification covers only the measured executable, path, and audited task distribution"
        in main
    )


def test_odi_reports_range_change_endpoint_reversal_and_phase_rationale() -> None:
    main = " ".join(MAIN.read_text(encoding="utf-8").split())
    appendix = APPENDIX.read_text(encoding="utf-8")

    assert "The level-1-minus-level-0 range change is $-0.360$" in main
    assert "[$-0.535$, $-0.205$]" in main
    assert "this post-outcome check does not establish equivalence" in main
    assert "interval is not contained in [$-0.5$, 0.5]" in main
    assert "interval straddles the pre-specified 0.5-return materiality reference" in main
    assert "indeterminate relative to the pre-specified" not in main
    assert "truncated rollout logs, replay-buffer slices, or fixed-duration capture windows" in main
    assert "stress cases, not prevalence estimates" in main
    assert "Success A/B" in appendix
    assert "91.60/96.58\\%" in appendix
    assert "96.58/94.63\\%" in appendix


def test_odi_states_unmeasured_efficiency_dimensions_precisely() -> None:
    main = " ".join(MAIN.read_text(encoding="utf-8").split())
    appendix = " ".join(APPENDIX.read_text(encoding="utf-8").split())

    # Untested conditions and unmeasured resources are named one by one.
    assert (
        "We did not test GPU-host DFC builds, real-time deadlines, transfer to physical "
        "robots, or foundation-model controllers, and we did not measure energy, memory, "
        "or tail latency" in main
    )
    assert "physical, efficiency, real-time" not in main
    assert "The lower exact $p$-value" not in appendix
    assert "additional positive sign comes from the sole negative level-0 policy" in appendix


def test_odi_omits_literal_identifiers_but_preserves_sampling_design() -> None:
    appendix = " ".join(APPENDIX.read_text(encoding="utf-8").split())
    rows = POPULATED_PROVENANCE_TEX.read_text(encoding="utf-8")

    for literal in (
        "111101", "121101", "122101", "123101", "136101", "134101", "103101", "9514", "18d1:9302"
    ):
        assert literal not in appendix + rows
    assert (
        "Capability, calibration, measurement, and outcome seed sets were disjoint" in appendix
    )
    assert "fixed before outcome inspection" in appendix
    assert "128 capability starts and 256 paired outcome starts per policy" in appendix
    assert "new 512-start block is disjoint from the original 512-start block" in appendix
    assert "policy seed as the independent unit" in appendix
    assert "sign exchangeability" in appendix
    assert "two-sided sign-only test" in appendix


def test_odi_scopes_walker2d_and_explains_policy_sign_change() -> None:
    source = " ".join(MAIN.read_text(encoding="utf-8").split())

    assert "Four Walker2d policies trained with proximal policy optimization (PPO) support only the local diagnostic" in source
    assert "Section~\\ref{sec:results-proxies} and \\appref{app:local-diagnostic}" in source
    assert "excluded from the 70 complete-task configurations" in source
    assert "CLAE ranks local Walker2d alerts better than action magnitude in selected windows" in source
    assert "Early and fixed-random nearly tie in mean paired return (0.031)" in source
    assert "informed levels 1--3 are positive for all eight policies" in source


def test_odi_interprets_scalar_matched_success_and_pins_secondary_audits() -> None:
    main = " ".join(MAIN.read_text(encoding="utf-8").split())
    appendix = " ".join(APPENDIX.read_text(encoding="utf-8").split())

    assert "by up to 4.98 percentage points in terminal success" in main
    assert "91.60/96.58\\%" in appendix
    assert "pre-outcome records pin the measured executables" in appendix
    assert "manifest" not in appendix.lower()
    assert "runner/configuration hashes" in appendix
    assert "Their conversion details are not described here" in appendix
    assert "use PPO 256--256 ReLU networks trained for 200k steps" in appendix
    assert "FetchReach use SAC 256--256 ReLU networks trained for 1M and 50k steps" in appendix
    assert "28--256--256--4 behavior-cloning controller" in appendix


def test_odi_defines_local_diagnostic_rules_and_held_out_outcomes() -> None:
    appendix = " ".join(APPENDIX.read_text(encoding="utf-8").split())

    assert r"m(o)=\min\{z-0.8,\;2.0-z,\;\theta+1.0,\;1.0-\theta\}" in appendix
    assert (
        "positive inside the healthy box, zero on its boundary, and negative outside" in appendix
    )
    assert (
        r"\|\tilde o_k-o_k\|_2>m(o_k)\quad\text{or}\quad m(\tilde o_k)\leq0" in appendix
    )
    assert "Earlier environment termination censors the comparison" in appendix
    assert "not a physical safety distance or a fall event" in appendix
    assert "injected full-state separation" not in appendix
    assert "binary ranking accuracy scores 1 when a metric ranks that backend higher" in appendix
    assert "0.061 [$-0.043$, 0.156] make it a miss" in appendix
    assert "trust-gated median relative error at most 0.10" in appendix
    assert "meet the target in 1/4" in appendix


def test_odi_trust_error_matches_metric_denominator_and_endpoint_scope() -> None:
    appendix = " ".join(APPENDIX.read_text(encoding="utf-8").split())
    main = " ".join(MAIN.read_text(encoding="utf-8").split())

    assert r"W=\operatorname{diag}(\sigma_z^{-2},\sigma_\theta^{-2},0,\ldots,0)" in appendix
    assert "variances estimated from each panel's FP32 observations" in appendix
    assert r"\gamma\simeq0.153333" in appendix
    assert r"\operatorname{median}_{i\in\mathcal G}" in appendix
    assert r"\frac{|\hat E_i-E_i|}{\max(E_i,10^{-300})}" in appendix
    assert "Within each held-out policy--path cell" in appendix
    assert "first alert or censoring time, or $H$ if neither occurs" in appendix
    assert "not matched-horizon fidelity" in appendix
    assert "does not isolate linearization error from endpoint timing" in appendix
    assert "predictions and observations were not always compared at the same horizon" in main
    assert "this failure does not isolate prediction error" in main


def test_odi_cites_static_ptq_calibration_sensitivity() -> None:
    main = MAIN.read_text(encoding="utf-8")
    references = (REPO_ROOT / "paper" / "references.bib").read_text(encoding="utf-8")

    assert "PTQ already depends on calibration-set size and distribution" in main
    assert "hubara2021smallcalibration,shang2024contrastivecalibration" in main
    assert "@inproceedings{hubara2021smallcalibration" in references
    assert "@inproceedings{shang2024contrastivecalibration" in references


def test_odi_contains_main_floats_and_checks_pdf_text_extraction() -> None:
    main = MAIN.read_text(encoding="utf-8")
    appendix = APPENDIX.read_text(encoding="utf-8")
    makefile = MAKEFILE.read_text(encoding="utf-8")

    figure_end = main.index(r"\end{figure}", main.index("figure_odi_artifact_task_outcomes.pdf"))
    implications = main.index(r"\section{Implications and limitations}")
    assert r"\FloatBarrier" in main[figure_end:implications]
    table_index = main.index(r"\label{tab:provenance-record}")
    assert main.index("Calibration rules and data are") < table_index
    assert table_index < main.index(r"We use \emph{toolchain--device path}")
    assert table_index < main.index(r"\section{Results}")
    assert r"\usepackage{cmap}" in main
    normalized_main = " ".join(main.split())
    assert "Figure~\\ref{fig:task-outcomes}B" in normalized_main
    assert "figure_odi_cross_policy_replication.pdf" not in main
    assert "figure_odi_cross_policy_replication.pdf" not in appendix
    assert "scripts/build_odi_qualification_contract_figure.py" in makefile
    assert "pdftotext -enc UTF-8 -raw" in makefile
    for token in ("email", "hailo8", "observation", "HailoRT 4.20.0"):
        assert f"grep -Fq '{token}'" in makefile
