from __future__ import annotations

import sys
import time
import traceback
import faulthandler
from contextlib import contextmanager

faulthandler.enable()
faulthandler.dump_traceback_later(
    300,      # dump stack every 5 minutes
    repeat=True,
    file=sys.stderr,
)

def log(msg: str) -> None:
    timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
    print(f"[{timestamp}] {msg}", flush=True)

@contextmanager
def timed_stage(seed: int, stage: str):
    log(f"seed={seed} START {stage}")
    t0 = time.perf_counter()
    try:
        yield
    except Exception:
        log(f"seed={seed} FAILED {stage}")
        traceback.print_exc()
        raise
    finally:
        elapsed = time.perf_counter() - t0
        log(f"seed={seed} END {stage} elapsed={elapsed:.3f}s")

import math
import multiprocessing as mp
import queue as queue_module
import traceback
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

import er_graph_gaussian_bn, observational_cpdag_gaussian, gaussian_rwm_checkpoint_eval, gaussian_discovery_baselines

try:
    from tqdm import tqdm
except Exception:
    def tqdm(iterable=None, *args, **kwargs):
        return iterable

from er_graph_gaussian_bn import (
    make_er_graph_gaussian_problem,
    make_gaussian_interventional_nll_scorer,
)

from observational_cpdag_gaussian import (
    make_observationally_estimated_cpdag_problem,
)

from gaussian_rwm_checkpoint_eval import (
    run_gaussian_rwm_with_checkpoints,
    evaluate_gaussian_rwm_checkpoints,
)

from gaussian_discovery_baselines import (
    evaluate_gies_and_igsp_at_checkpoint,
)


# ---------------------------------------------------------------------
# Compatibility diagnostics
# ---------------------------------------------------------------------


def canonical_dag(dag_edges):
    return tuple(sorted((int(u), int(v)) for u, v in dag_edges))


def cpdag_skeleton_edges(cpdag_edges):
    edge_set = set((int(u), int(v)) for u, v in cpdag_edges)
    return {
        tuple(sorted((u, v)))
        for u, v in edge_set
        if u != v
    }


def cpdag_directed_edges(cpdag_edges):
    edge_set = set((int(u), int(v)) for u, v in cpdag_edges)
    return {
        (u, v)
        for u, v in edge_set
        if u != v and (v, u) not in edge_set
    }


def true_dag_compatible_with_cpdag(true_dag_edges, estimated_cpdag_edges):
    """
    Exact compatibility check: true DAG must have the same skeleton as the
    estimated CPDAG, and every compelled estimated direction must agree.
    """
    true_edges = set((int(u), int(v)) for u, v in true_dag_edges)
    true_skeleton = {
        tuple(sorted((u, v)))
        for u, v in true_edges
        if u != v
    }

    est_edge_set = set((int(u), int(v)) for u, v in estimated_cpdag_edges)
    est_skeleton = cpdag_skeleton_edges(estimated_cpdag_edges)

    missing_skeleton = sorted(true_skeleton - est_skeleton)
    extra_skeleton = sorted(est_skeleton - true_skeleton)

    orientation_conflicts = []

    for u, v in est_edge_set:
        if u == v:
            continue

        # Directed u -> v in estimated CPDAG.
        if (v, u) not in est_edge_set:
            if (u, v) not in true_edges:
                orientation_conflicts.append((u, v))

    compatible = (
        len(missing_skeleton) == 0
        and len(extra_skeleton) == 0
        and len(orientation_conflicts) == 0
    )

    return {
        "compatible": bool(compatible),
        "num_missing_skeleton": len(missing_skeleton),
        "num_extra_skeleton": len(extra_skeleton),
        "num_orientation_conflicts": len(orientation_conflicts),
        "missing_skeleton": missing_skeleton,
        "extra_skeleton": extra_skeleton,
        "orientation_conflicts": sorted(orientation_conflicts),
    }

def cpdag_diagnostics(
    *,
    cpdag_edges,
    n: int,
    max_indegree: int,
):
    edge_set = set((int(u), int(v)) for u, v in cpdag_edges)

    undirected_pairs = []
    directed_edges = []

    for u, v in edge_set:
        if u == v:
            continue

        if (v, u) in edge_set:
            if u < v:
                undirected_pairs.append((u, v))
        else:
            directed_edges.append((u, v))

    # Union-find over undirected part.
    parent = list(range(n))

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[rb] = ra

    for u, v in undirected_pairs:
        union(u, v)

    components = {}

    for v in range(n):
        components.setdefault(find(v), []).append(v)

    undirected_component_sizes = sorted(
        [len(c) for c in components.values()],
        reverse=True,
    )

    undirected_degree = [0] * n
    directed_in_degree = [0] * n
    directed_out_degree = [0] * n

    for u, v in undirected_pairs:
        undirected_degree[u] += 1
        undirected_degree[v] += 1

    for u, v in directed_edges:
        directed_out_degree[u] += 1
        directed_in_degree[v] += 1

    # Crude count of local candidate parent sets.
    num_candidate_parent_sets = 0
    max_candidate_parent_sets_per_node = 0

    for v in range(n):
        possible_parents = [
            u for u in range(n)
            if u != v and (u, v) in edge_set
        ]

        m = len(possible_parents)
        count_v = sum(
            math.comb(m, r)
            for r in range(min(max_indegree, m) + 1)
        )

        num_candidate_parent_sets += count_v
        max_candidate_parent_sets_per_node = max(
            max_candidate_parent_sets_per_node,
            count_v,
        )

    return {
        "n": int(n),
        "num_cpdag_edge_entries": int(len(cpdag_edges)),
        "num_undirected_pairs": int(len(undirected_pairs)),
        "num_directed_edges": int(len(directed_edges)),
        "largest_undirected_component": int(undirected_component_sizes[0] if undirected_component_sizes else 0),
        "num_undirected_components": int(len(undirected_component_sizes)),
        "max_undirected_degree": int(max(undirected_degree) if undirected_degree else 0),
        "max_directed_in_degree": int(max(directed_in_degree) if directed_in_degree else 0),
        "max_directed_out_degree": int(max(directed_out_degree) if directed_out_degree else 0),
        "num_candidate_parent_sets": int(num_candidate_parent_sets),
        "max_candidate_parent_sets_per_node": int(max_candidate_parent_sets_per_node),
    }

class CPDAGEstimationTimeout(TimeoutError):
    pass


def _estimate_observational_cpdag_worker(
    result_queue,
    problem_oracle,
    candidate_max_indegree: int,
    ridge_lambda: float,
    min_sigma2: float,
    gies_debug: int,
    validate_sampler: bool,
):
    """
    Worker used to run the expensive observational GIES step in a separate
    process. This lets the parent terminate the step if GIES gets stuck in a
    hard seed.
    """
    try:
        result = make_observationally_estimated_cpdag_problem(
            problem=problem_oracle,
            candidate_max_indegree=candidate_max_indegree,
            ridge_lambda=ridge_lambda,
            min_sigma2=min_sigma2,
            gies_debug=gies_debug,
            validate_sampler=validate_sampler,
        )
        result_queue.put(("ok", result))

    except BaseException as e:
        result_queue.put(("error", repr(e), traceback.format_exc()))


def estimate_observational_cpdag_with_timeout(
    *,
    problem_oracle,
    candidate_max_indegree: int,
    ridge_lambda: float = 1e-6,
    min_sigma2: float = 1e-6,
    gies_debug: int = 0,
    validate_sampler: bool = True,
    timeout_seconds: Optional[float] = None,
):
    """
    Estimate the observational CPDAG, optionally enforcing a hard timeout.

    This is intentionally process-based rather than thread-based, because a
    Python thread cannot be safely killed if the GIES search gets stuck.
    """
    if timeout_seconds is None:
        return make_observationally_estimated_cpdag_problem(
            problem=problem_oracle,
            candidate_max_indegree=candidate_max_indegree,
            ridge_lambda=ridge_lambda,
            min_sigma2=min_sigma2,
            gies_debug=gies_debug,
            validate_sampler=validate_sampler,
        )

    ctx = mp.get_context("spawn")
    result_queue = ctx.Queue(maxsize=1)

    proc = ctx.Process(
        target=_estimate_observational_cpdag_worker,
        args=(
            result_queue,
            problem_oracle,
            int(candidate_max_indegree),
            float(ridge_lambda),
            float(min_sigma2),
            int(gies_debug),
            bool(validate_sampler),
        ),
    )

    proc.start()
    proc.join(float(timeout_seconds))

    if proc.is_alive():
        proc.terminate()
        proc.join(10)

        if proc.is_alive():
            try:
                proc.kill()
            except AttributeError:
                pass
            proc.join(10)

        raise CPDAGEstimationTimeout(
            f"observational CPDAG estimation exceeded "
            f"{float(timeout_seconds):.1f} seconds"
        )

    if proc.exitcode != 0 and result_queue.empty():
        raise RuntimeError(
            f"observational CPDAG worker exited with code {proc.exitcode} "
            "without returning a result"
        )

    try:
        status, payload = result_queue.get_nowait()
    except queue_module.Empty as e:
        raise RuntimeError(
            "observational CPDAG worker finished without returning a result"
        ) from e

    if status == "ok":
        return payload

    if status == "error":
        error_repr, tb = payload
        raise RuntimeError(
            "observational CPDAG worker failed:\n"
            f"{error_repr}\n\n{tb}"
        )

    raise RuntimeError(f"Unknown worker status: {status!r}")


def _seed_parameter_row(
    *,
    seed: int,
    status: str,
    seconds: float,
    n: int,
    edge_prob: float,
    num_observational_samples: int,
    num_interventional_samples: int,
    train_rounds: int,
    test_start_round: int,
    test_end_round: int,
    candidate_max_indegree: int,
    eta: float,
    num_mc_samples: int,
    error: Optional[str] = None,
    skip_reason: Optional[str] = None,
) -> Dict[str, Any]:
    row = {
        "seed": int(seed),
        "status": status,
        "seconds": float(seconds),

        "n": int(n),
        "edge_prob": float(edge_prob),
        "num_observational_samples": int(num_observational_samples),
        "num_interventional_samples": int(num_interventional_samples),
        "train_rounds": int(train_rounds),
        "test_start_round": int(test_start_round),
        "test_end_round": int(test_end_round),
        "candidate_max_indegree": int(candidate_max_indegree),
        "eta": float(eta),
        "num_mc_samples": int(num_mc_samples),
    }

    if error is not None:
        row["error"] = error

    if skip_reason is not None:
        row["skip_reason"] = skip_reason

    return row

# ---------------------------------------------------------------------
# Summary extraction helpers
# ---------------------------------------------------------------------


def _get_method_value(
    summary: pd.DataFrame,
    method: str,
    col: str = "mean_nll_per_node",
    default=np.nan,
):
    rows = summary[summary["method"] == method]

    if len(rows) == 0:
        return default

    return float(rows.iloc[0][col])


def _get_method_row(
    summary: pd.DataFrame,
    method: str,
) -> Optional[pd.Series]:
    rows = summary[summary["method"] == method]

    if len(rows) == 0:
        return None

    return rows.iloc[0]


def _paired_rwm_gies_difference(
    rwm_eval,
    gies_eval,
    rwm_col: str = "posterior_mixture_nll_per_node_mc",
) -> Dict[str, float]:
    rwm_df = rwm_eval.per_round[["round", rwm_col]].rename(
        columns={rwm_col: "rwm_nll_per_node"}
    )

    gies_df = gies_eval.per_round[["round", "nll_per_node"]].rename(
        columns={"nll_per_node": "gies_nll_per_node"}
    )

    paired = rwm_df.merge(gies_df, on="round")
    paired["diff_rwm_minus_gies"] = (
        paired["rwm_nll_per_node"] - paired["gies_nll_per_node"]
    )

    diff = paired["diff_rwm_minus_gies"]

    return {
        "paired_rwm_minus_gies_mean": float(diff.mean()),
        "paired_rwm_minus_gies_se": float(diff.std(ddof=1) / math.sqrt(len(diff))),
        "paired_num_rounds": int(len(diff)),
    }


# ---------------------------------------------------------------------
# One seed
# ---------------------------------------------------------------------


def run_one_seed_experiment(
    seed: int,
    *,
    n: int = 20,
    edge_prob: float = 0.06,
    num_observational_samples: int = 50_000,
    num_interventional_samples: int = 1_000,
    train_rounds: int = 600,
    test_start_round: int = 600,
    test_end_round: int = 1_000,
    graph_family: str = "er_chordal",
    target_style: str = "atomic",
    intervention_value_mode: str = "normal",
    intervention_std: float = 1.0,
    noise_std_low: float = 1.5,
    noise_std_high: float = 2.5,
    coef_low: float = 0.5,
    coef_high: float = 1.5,
    candidate_max_indegree: int = 5,
    eta: float = 1.0,
    num_mc_samples: int = 2_000,
    min_samples_per_intervention_env: int = 5,
    show_inner_progress: bool = False,
    cpdag_estimation_timeout_seconds: Optional[float] = 600.0,
    skip_on_cpdag_estimation_timeout: bool = True,
    skip_if_full_undirected_component: bool = True,
) -> Tuple[Dict[str, Any], pd.DataFrame]:
    """
    Run one seed and return:

        seed_row:
            one-row summary dictionary.

        long_summary:
            method-level summary rows for this seed.
    """
    start_time = time.perf_counter()

    # 1. Generate synthetic Gaussian problem.
    with timed_stage(seed, "generate_problem"):
        problem_oracle = make_er_graph_gaussian_problem(
            n=n,
            edge_prob=edge_prob,
            num_observational_samples=num_observational_samples,
            num_interventional_samples=num_interventional_samples,
            seed=seed,
            graph_family=graph_family,
            target_style=target_style,
            intervention_value_mode=intervention_value_mode,
            intervention_std=intervention_std,
            noise_std_low=noise_std_low,
            noise_std_high=noise_std_high,
            coef_low=coef_low,
            coef_high=coef_high,
            candidate_max_indegree=candidate_max_indegree,
        )

    # 2. Estimate CPDAG from observational data.
    #
    # Some seeds produce observational GIES searches with very high tail
    # latency. We therefore run this stage in a separate process and skip
    # the seed if the estimation itself exceeds the specified timeout.
    try:
        with timed_stage(seed, "estimate_observational_cpdag"):
            problem_est, cpdag_diag = estimate_observational_cpdag_with_timeout(
                problem_oracle=problem_oracle,
                candidate_max_indegree=candidate_max_indegree,
                ridge_lambda=1e-6,
                min_sigma2=1e-6,
                gies_debug=0,
                validate_sampler=True,
                timeout_seconds=cpdag_estimation_timeout_seconds,
            )

    except CPDAGEstimationTimeout as e:
        if not skip_on_cpdag_estimation_timeout:
            raise

        elapsed = time.perf_counter() - start_time

        seed_row = _seed_parameter_row(
            seed=seed,
            status="skipped_cpdag_estimation_timeout",
            seconds=elapsed,
            n=n,
            edge_prob=edge_prob,
            num_observational_samples=num_observational_samples,
            num_interventional_samples=num_interventional_samples,
            train_rounds=train_rounds,
            test_start_round=test_start_round,
            test_end_round=test_end_round,
            candidate_max_indegree=candidate_max_indegree,
            eta=eta,
            num_mc_samples=num_mc_samples,
            error=repr(e),
            skip_reason="observational CPDAG estimation timed out",
        )

        log(f"seed={seed} SKIPPED: {seed_row['skip_reason']}")

        return seed_row, pd.DataFrame()

    with timed_stage(seed, "cpdag_diagnostics"):
        diag = cpdag_diagnostics(
            cpdag_edges=problem_est.cpdag_edges,
            n=problem_est.n,
            max_indegree=candidate_max_indegree,
        )
        log(f"seed={seed} CPDAG diagnostics: {diag}")

    # Skip seeds whose estimated CPDAG has one undirected component
    # containing all nodes. These are precisely the cases that make the
    # downstream weighted-MEC step unrepresentative of the bounded-width
    # regime targeted in this experiment.
    if (
        skip_if_full_undirected_component
        and diag["num_undirected_pairs"] > 0
        and diag["largest_undirected_component"] >= problem_est.n
    ):
        elapsed = time.perf_counter() - start_time

        compat = true_dag_compatible_with_cpdag(
            true_dag_edges=problem_oracle.true_dag_edges,
            estimated_cpdag_edges=problem_est.cpdag_edges,
        )

        seed_row = _seed_parameter_row(
            seed=seed,
            status="skipped_full_undirected_component",
            seconds=elapsed,
            n=n,
            edge_prob=edge_prob,
            num_observational_samples=num_observational_samples,
            num_interventional_samples=num_interventional_samples,
            train_rounds=train_rounds,
            test_start_round=test_start_round,
            test_end_round=test_end_round,
            candidate_max_indegree=candidate_max_indegree,
            eta=eta,
            num_mc_samples=num_mc_samples,
            skip_reason=(
                "estimated CPDAG has an undirected component containing all nodes"
            ),
        )

        seed_row.update(
            {
                "true_num_edges": len(problem_oracle.true_dag_edges),
                "estimated_cpdag_num_edges_directed_representation": len(problem_est.cpdag_edges),

                "cpdag_compatible": compat["compatible"],
                "cpdag_missing_skeleton": compat["num_missing_skeleton"],
                "cpdag_extra_skeleton": compat["num_extra_skeleton"],
                "cpdag_orientation_conflicts": compat["num_orientation_conflicts"],

                "cpdag_diag_skeleton_shd": cpdag_diag.get("skeleton_shd", np.nan),
                "cpdag_diag_true_skeleton_edges": cpdag_diag.get("true_num_skeleton_edges", np.nan),
                "cpdag_diag_estimated_skeleton_edges": cpdag_diag.get("estimated_num_skeleton_edges", np.nan),
                "cpdag_sampler_ok": cpdag_diag.get("sampler_validation_ok", None),

                "cpdag_num_cpdag_edge_entries": diag["num_cpdag_edge_entries"],
                "cpdag_num_undirected_pairs": diag["num_undirected_pairs"],
                "cpdag_num_directed_edges": diag["num_directed_edges"],
                "cpdag_largest_undirected_component": diag["largest_undirected_component"],
                "cpdag_num_undirected_components": diag["num_undirected_components"],
                "cpdag_max_undirected_degree": diag["max_undirected_degree"],
                "cpdag_max_directed_in_degree": diag["max_directed_in_degree"],
                "cpdag_max_directed_out_degree": diag["max_directed_out_degree"],
                "cpdag_num_candidate_parent_sets": diag["num_candidate_parent_sets"],
                "cpdag_max_candidate_parent_sets_per_node": diag["max_candidate_parent_sets_per_node"],
            }
        )

        log(f"seed={seed} SKIPPED: {seed_row['skip_reason']}")

        return seed_row, pd.DataFrame()

    compat = true_dag_compatible_with_cpdag(
            true_dag_edges=problem_oracle.true_dag_edges,
            estimated_cpdag_edges=problem_est.cpdag_edges,
        )


    # 3. RWM on estimated CPDAG.
    scorer = make_gaussian_interventional_nll_scorer(problem_est)
    with timed_stage(seed, "run_rwm_checkpoints"):
        rwm_checkpoint_run = run_gaussian_rwm_with_checkpoints(
            problem=problem_est,
            max_indegree=candidate_max_indegree,
            checkpoints=[train_rounds],
            eta=eta,
            default_log_score=None,
            show_progress=show_inner_progress,
        )

    with timed_stage(seed, "evaluate_rwm_checkpoints"):
        rwm_checkpoint_eval = evaluate_gaussian_rwm_checkpoints(
            problem=problem_est,
            checkpoint_run=rwm_checkpoint_run,
            max_indegree=candidate_max_indegree,
            scorer=scorer,
            test_start_round=test_start_round,
            test_end_round=test_end_round,
            num_posterior_dag_samples=num_mc_samples,
            num_uniform_dag_samples=num_mc_samples,
            default_log_score=None,
            include_uniform_baseline=True,
            show_progress=show_inner_progress,
        )

    rwm_summary = rwm_checkpoint_eval.summary.copy()

    # 4. GIES baseline at the same checkpoint.
    with timed_stage(seed, "evaluate_gies_igsp"):
        gies_summary, gies_fits, gies_evals = evaluate_gies_and_igsp_at_checkpoint(
            problem=problem_est,
            train_rounds=train_rounds,
            test_start_round=test_start_round,
            test_end_round=test_end_round,
            run_gies=True,
            run_igsp=False,
            min_samples_per_intervention_env=min_samples_per_intervention_env,
            show_progress=show_inner_progress,
        )

    gies_summary = gies_summary.copy()

    if "train_rounds" not in gies_summary.columns:
        gies_summary.insert(0, "train_rounds", train_rounds)

    # 5. Combined long summary.
    long_summary = pd.concat(
        [rwm_summary, gies_summary],
        ignore_index=True,
        sort=False,
    )

    long_summary.insert(0, "seed", seed)

    # 6. Paired RWM-vs-GIES difference.
    paired_stats = _paired_rwm_gies_difference(
        rwm_eval=rwm_checkpoint_eval.evals_by_checkpoint[train_rounds],
        gies_eval=gies_evals["GIES"],
        rwm_col="posterior_mixture_nll_per_node_mc",
    )

    # 7. One-row summary for this seed.
    rwm_mix = _get_method_value(
        long_summary,
        "RWM posterior mixture",
        "mean_nll_per_node",
    )
    rwm_expected = _get_method_value(
        long_summary,
        "RWM expected DAG",
        "mean_nll_per_node",
    )
    rwm_map = _get_method_value(
        long_summary,
        "RWM sampled MAP DAG",
        "mean_nll_per_node",
    )
    uniform_mix = _get_method_value(
        long_summary,
        "Uniform MEC mixture",
        "mean_nll_per_node",
    )
    uniform_expected = _get_method_value(
        long_summary,
        "Uniform MEC expected DAG",
        "mean_nll_per_node",
    )
    true_oracle = _get_method_value(
        long_summary,
        "True DAG oracle",
        "mean_nll_per_node",
    )
    gies = _get_method_value(
        long_summary,
        "GIES",
        "mean_nll_per_node",
    )

    gies_row = _get_method_row(long_summary, "GIES")
    gies_num_edges = (
        np.nan
        if gies_row is None or "num_edges" not in long_summary.columns
        else float(gies_row.get("num_edges", np.nan))
    )

    elapsed = time.perf_counter() - start_time

    seed_row = {
        "seed": seed,
        "status": "ok",
        "seconds": elapsed,

        "n": n,
        "edge_prob": edge_prob,
        "num_observational_samples": num_observational_samples,
        "num_interventional_samples": num_interventional_samples,
        "train_rounds": train_rounds,
        "test_start_round": test_start_round,
        "test_end_round": test_end_round,
        "candidate_max_indegree": candidate_max_indegree,
        "eta": eta,
        "num_mc_samples": num_mc_samples,

        "true_num_edges": len(problem_oracle.true_dag_edges),
        "estimated_cpdag_num_edges_directed_representation": len(problem_est.cpdag_edges),
        "gies_num_edges": gies_num_edges,

        "cpdag_compatible": compat["compatible"],
        "cpdag_missing_skeleton": compat["num_missing_skeleton"],
        "cpdag_extra_skeleton": compat["num_extra_skeleton"],
        "cpdag_orientation_conflicts": compat["num_orientation_conflicts"],

        "cpdag_diag_skeleton_shd": cpdag_diag.get("skeleton_shd", np.nan),
        "cpdag_diag_true_skeleton_edges": cpdag_diag.get("true_num_skeleton_edges", np.nan),
        "cpdag_diag_estimated_skeleton_edges": cpdag_diag.get("estimated_num_skeleton_edges", np.nan),
        "cpdag_sampler_ok": cpdag_diag.get("sampler_validation_ok", None),

        "rwm_posterior_mixture_nll_per_node": rwm_mix,
        "rwm_expected_dag_nll_per_node": rwm_expected,
        "rwm_sampled_map_nll_per_node": rwm_map,
        "uniform_mec_mixture_nll_per_node": uniform_mix,
        "uniform_mec_expected_nll_per_node": uniform_expected,
        "true_dag_oracle_nll_per_node": true_oracle,
        "gies_nll_per_node": gies,

        "rwm_minus_true": rwm_mix - true_oracle,
        "rwm_minus_gies": rwm_mix - gies,
        "rwm_minus_uniform_mixture": rwm_mix - uniform_mix,
        "gies_minus_true": gies - true_oracle,
        "uniform_mixture_minus_true": uniform_mix - true_oracle,

        **paired_stats,
    }

    return seed_row, long_summary


# ---------------------------------------------------------------------
# Multi-seed driver
# ---------------------------------------------------------------------


def run_multi_seed_experiment(
    seeds: Sequence[int],
    *,
    output_dir: str | Path = "multi_seed_results",
    save_after_each_seed: bool = True,
    continue_on_error: bool = True,
    **kwargs,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Run multiple seeds and save both wide and long summaries.

    Returns:
        wide_df:
            one row per seed.

        long_df:
            one row per seed/method.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    wide_rows: List[Dict[str, Any]] = []
    long_summaries: List[pd.DataFrame] = []

    iterator = tqdm(list(seeds), desc="Multi-seed experiment")

    for seed in iterator:
        iterator.set_postfix({"seed": seed})

        try:
            seed_row, long_summary = run_one_seed_experiment(
                seed=int(seed),
                **kwargs,
            )

            wide_rows.append(seed_row)

            if long_summary is not None and len(long_summary) > 0:
                long_summaries.append(long_summary)

            if seed_row.get("status") == "ok":
                print(
                    f"seed={seed} ok | "
                    f"compatible={seed_row['cpdag_compatible']} | "
                    f"RWM={seed_row['rwm_posterior_mixture_nll_per_node']:.6f} | "
                    f"GIES={seed_row['gies_nll_per_node']:.6f} | "
                    f"oracle={seed_row['true_dag_oracle_nll_per_node']:.6f}"
                )
            else:
                print(
                    f"seed={seed} {seed_row.get('status')} | "
                    f"reason={seed_row.get('skip_reason', '')}"
                )

        except Exception as e:
            error_row = {
                "seed": int(seed),
                "status": "error",
                "error": repr(e),
                "traceback": traceback.format_exc(),
            }

            wide_rows.append(error_row)

            print(f"seed={seed} ERROR: {repr(e)}")

            if not continue_on_error:
                raise

        wide_df = pd.DataFrame(wide_rows)

        if len(long_summaries) > 0:
            long_df = pd.concat(long_summaries, ignore_index=True, sort=False)
        else:
            long_df = pd.DataFrame()

        if save_after_each_seed:
            wide_df.to_csv(output_dir / "multi_seed_summary.csv", index=False)
            long_df.to_csv(output_dir / "multi_seed_long_summary.csv", index=False)

    wide_df = pd.DataFrame(wide_rows)

    if len(long_summaries) > 0:
        long_df = pd.concat(long_summaries, ignore_index=True, sort=False)
    else:
        long_df = pd.DataFrame()

    wide_df.to_csv(output_dir / "multi_seed_summary.csv", index=False)
    long_df.to_csv(output_dir / "multi_seed_long_summary.csv", index=False)

    return wide_df, long_df

def main():
    wide_df_smoke, long_df_smoke = run_multi_seed_experiment(
        seeds=range(100, 120),
        output_dir="multi_seed_results_smoke",
        n=20,
        edge_prob=0.06,
        num_observational_samples=100_000,
        num_interventional_samples=1_000,
        train_rounds=600,
        test_start_round=600,
        test_end_round=1_000,

        graph_family="er_chordal",
        target_style="atomic",
        intervention_value_mode="normal",
        intervention_std=1.0,
        noise_std_low=1.5,
        noise_std_high=2.5,
        candidate_max_indegree=5,

        eta=1.1,
        num_mc_samples=500,
        min_samples_per_intervention_env=5,
        show_inner_progress=True,
        cpdag_estimation_timeout_seconds=800.0,
        skip_on_cpdag_estimation_timeout=True,
        skip_if_full_undirected_component=True,
    )
#    wide_df_smoke, long_df_smoke = run_one_seed_experiment(seed=124)

    print(wide_df_smoke)



if __name__ == "__main__":
    main()