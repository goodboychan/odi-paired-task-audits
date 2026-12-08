#!/usr/bin/env python3
"""Frozen-rule paired task decisions; holdout is an uncertain reference."""
from __future__ import annotations

import hashlib
import re

import numpy as np


def numeric_contract(protocol):
    d, a = protocol["decisions"], protocol["analysis"]
    n = re.search(r"(\d+) replicates", d["interval"])
    alpha = re.search(r"alpha=([0-9.]+)/(\d+)", d["interval"])
    seed = re.search(r"SeedSequence\(\[(\d+), policy_index, block_code\]\)", d["bootstrap_rng"])
    codes = re.search(r"audit=(\d+), holdout=(\d+)", d["bootstrap_rng"])
    cohort = re.fullmatch(r"(\d+) paired policy-bootstrap replicates with PCG64 seed (\d+); percentile linear quantiles with alpha=([0-9.]+)/(\d+) across three primary contrasts; approximate descriptive uncertainty for eight policies, no exact sign-flip test", a["cohort_intervals"])
    if any(x is None for x in (n, alpha, seed, codes, cohort)):
        raise ValueError("protocol statistical wording changed; require a reviewed numeric supplement")
    if int(alpha[2]) != protocol["compile"]["artifacts_per_policy"] or int(cohort[4]) != len(a["primary_estimands"]):
        raise ValueError("statistical family differs from registered family")
    return {"replicates": int(n[1]), "alpha": float(alpha[1]), "family_size": int(alpha[2]),
            "seed": int(seed[1]), "block_codes": {"audit": int(codes[1]), "holdout": int(codes[2])},
            "quantile_method": d["quantile_method"], "cohort_replicates": int(cohort[1]),
            "cohort_seed": int(cohort[2]), "cohort_alpha": float(cohort[3]) / int(cohort[4])}


def paired_draws(losses, contract, index, block):
    losses = np.asarray(losses, dtype=np.float64)
    if losses.ndim != 2 or not len(losses) or not np.isfinite(losses).all():
        raise ValueError("invalid paired loss matrix")
    rng = np.random.Generator(np.random.PCG64(np.random.SeedSequence(
        [contract["seed"], index, contract["block_codes"][block]])))
    draws = np.empty((contract["replicates"], losses.shape[1]))
    digest = hashlib.sha256()
    # Bounded memory; same RNG stream and shared indices across every artifact.
    for start in range(0, len(draws), 256):
        count = min(256, len(draws) - start)
        indices = rng.integers(len(losses), size=(count, len(losses)))
        digest.update(indices.astype("<i8").tobytes())
        draws[start:start + count] = losses[indices].mean(axis=1)
    return draws, digest.hexdigest()


def interval_status(lower, upper, tolerance):
    return "approve" if upper < tolerance else "reject" if lower > tolerance else "defer"


def margin_status(mean, tolerance, tau):
    return "approve" if mean < tolerance - tau else "reject" if mean > tolerance + tau else "defer"


def decide(losses, protocol, policy_index, block):
    c = numeric_contract(protocol)
    losses = np.asarray(losses, dtype=np.float64)
    if losses.shape != (protocol["seed_blocks"][block]["count"], c["family_size"]):
        raise ValueError("incomplete task episode/artifact grid")
    draws, digest = paired_draws(losses, c, policy_index, block)
    q = c["alpha"] / c["family_size"] / 2
    bounds = np.quantile(draws, [q, 1 - q], axis=0, method=c["quantile_method"])
    means = losses.mean(axis=0)
    tolerance = protocol["task"]["tolerance"]
    methods = {protocol["decisions"]["primary_method"]:
               [interval_status(lo, hi, tolerance) for lo, hi in bounds.T],
               "mean_cutoff": [margin_status(m, tolerance, 0) for m in means]}
    for tau in protocol["decisions"]["comparators"]["secondary_tau_grid"]:
        methods[f"mean_margin_{tau:g}"] = [margin_status(m, tolerance, tau) for m in means]
    count = methods[protocol["decisions"]["primary_method"]].count("defer")
    order = np.argsort(np.abs(means - tolerance), kind="stable")
    # Allocation diagnostic only: non-selected exact ties approve, specified in supplement.
    matched = ["approve" if m <= tolerance else "reject" for m in means]
    for j in order[:count]:
        matched[j] = "defer"
    methods["matched_count_allocation_diagnostic"] = matched
    levels = protocol["compile"]["levels"]
    if len(levels) != 2:
        raise ValueError("fidelity intervention contrast requires two registered levels")
    # Return L3-L0 = loss L0-L3; these are secondary paired contrasts, not FP32 qualification.
    delta = losses[:, ::2] - losses[:, 1::2]
    delta_draws = draws[:, ::2] - draws[:, 1::2]
    q_delta = c["alpha"] / delta.shape[1] / 2
    delta_bounds = np.quantile(delta_draws, [q_delta, 1 - q_delta], axis=0, method=c["quantile_method"])
    return {"mean_losses": means.tolist(), "family_intervals": bounds.T.tolist(), "methods": methods,
            "shared_resampling_sha256": digest, "block": block, "policy_index": policy_index,
            "secondary_return_change": {"mean": delta.mean(axis=0).tolist(), "family_intervals": delta_bounds.T.tolist(),
                "negative_means": int(np.sum(delta.mean(axis=0) < 0)),
                "negative_intervals": int(np.sum(delta_bounds[1] < 0)),
                "material_harm_intervals": int(np.sum(delta_bounds[1] < -tolerance))}}


def table_metrics(decisions, reference):
    labels = ("approve", "reject", "defer")
    if len(decisions) != len(reference) or not decisions:
        raise ValueError("invalid decision/reference support")
    table = np.zeros((len(labels), len(labels)), dtype=int)
    for d, r in zip(decisions, reference, strict=True):
        table[labels.index(d), labels.index(r)] += 1
    counts = table.sum(axis=1)
    return {"labels": {"decision": list(labels), "holdout": ["compatible", "degraded", "unresolved"]},
            "table": table.tolist(), "decisions": dict(zip(labels, counts.tolist(), strict=True)),
            "total": len(decisions), "approval_conflicts": int(table[0, 1]), "rejection_conflicts": int(table[1, 0]),
            "approval_conflict_fraction": float(table[0, 1] / counts[0]) if counts[0] else None,
            "rejection_conflict_fraction": float(table[1, 0] / counts[1]) if counts[1] else None,
            "unresolved_holdout": int(table[:, 2].sum()),
            "unconditional": [float(table[0, 1] / len(decisions)), float(table[1, 0] / len(decisions)),
                              float(counts[2] / len(decisions))]}


def compare(audits, holdouts, protocol):
    if len(audits) != protocol["cohort"]["policy_count"] or len(holdouts) != len(audits):
        raise ValueError("full policy cohort required")
    primary = protocol["decisions"]["primary_method"]
    tau = protocol["decisions"]["comparators"]["primary_mean_margin_tau"]
    per_policy, contrasts = [], []
    for index, (audit, holdout) in enumerate(zip(audits, holdouts, strict=True)):
        if audit["policy_index"] != index or holdout["policy_index"] != index:
            raise ValueError("policy pairing/order differs")
        metrics = {name: table_metrics(values, holdout["methods"][primary]) for name, values in audit["methods"].items()}
        contrasts.append(np.asarray(metrics[primary]["unconditional"]) - metrics[f"mean_margin_{tau:g}"]["unconditional"])
        per_policy.append(metrics)
    values = np.asarray(contrasts)
    c = numeric_contract(protocol)
    rng = np.random.Generator(np.random.PCG64(c["cohort_seed"]))
    draw = values[rng.integers(len(values), size=(c["cohort_replicates"], len(values)))].mean(axis=1)
    bounds = np.quantile(draw, [c["cohort_alpha"] / 2, 1 - c["cohort_alpha"] / 2], axis=0, method=c["quantile_method"])
    pooled = {name: np.sum([p[name]["table"] for p in per_policy], axis=0).tolist() for name in per_policy[0]}
    return {"per_policy": per_policy, "pooled_tables": pooled, "primary_estimands": protocol["analysis"]["primary_estimands"],
            "primary_contrast_means": values.mean(axis=0).tolist(), "primary_contrast_intervals": bounds.T.tolist(),
            "holdout_is_ground_truth": False, "prospective_uniform_superiority_claim": False}
