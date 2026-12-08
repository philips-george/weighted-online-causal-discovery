from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

import math
import numpy as np
import pandas as pd

try:
    from tqdm.auto import tqdm
except ImportError:
    def tqdm(iterable=None, *args, **kwargs):
        return iterable

try:
    import cliquepicking as cp
except ImportError:
    cp = None


from synthetic_binary_bn import (
    Edge,
    ParentSet,
    parents_from_dag_edges,
)

from er_graph_gaussian_bn import (
    GaussianLocalModel,
    fit_gaussian_regression,
    gaussian_conditional_log_prob,
)

def canonical_target(target: Sequence[int]) -> ParentSet:
    return tuple(sorted(int(v) for v in target))


def build_environment_data_from_problem(
    problem,
    end_round: int,
    min_samples_per_intervention_env: int = 2,
) -> Tuple[List[np.ndarray], List[List[int]], List[ParentSet]]:
    """
    Build environment-specific data for GIES/IGSP.

    Returns:
        data_envs:
            [observational_data, intervention_env_1, ..., intervention_env_k]

        intervention_targets_for_gies:
            [[], target_1, ..., target_k]

        non_observational_targets:
            [target_1, ..., target_k]

    Interventional samples are grouped by their intervention target set.
    """
    if end_round < 0 or end_round > problem.intervention_samples.shape[0]:
        raise ValueError("end_round is outside the available intervention stream.")

    grouped_indices: Dict[ParentSet, List[int]] = {}

    for t in range(end_round):
        target = canonical_target(problem.intervention_targets[t])
        grouped_indices.setdefault(target, []).append(t)

    data_envs: List[np.ndarray] = [problem.observational_data]
    targets_for_gies: List[List[int]] = [[]]
    non_observational_targets: List[ParentSet] = []

    for target, indices in sorted(grouped_indices.items()):
        if len(indices) < min_samples_per_intervention_env:
            continue

        env_data = problem.intervention_samples[indices, :]

        data_envs.append(env_data)
        targets_for_gies.append(list(target))
        non_observational_targets.append(target)

    if len(data_envs) == 1:
        raise ValueError(
            "No interventional environment has enough samples. "
            "Increase end_round or lower min_samples_per_intervention_env."
        )

    return data_envs, targets_for_gies, non_observational_targets


def adjacency_matrix_to_cpdag_edge_list(A: np.ndarray) -> List[Edge]:
    """
    Convert a CPDAG adjacency matrix to the edge-list convention used by
    cliquepicking:

        directed i -> j:
            include (i, j) only

        undirected i - j:
            include both (i, j) and (j, i)
    """
    A = np.asarray(A)
    n = A.shape[0]

    edges: List[Edge] = []

    for i in range(n):
        for j in range(n):
            if i == j:
                continue

            if A[i, j] != 0:
                edges.append((int(i), int(j)))

    return sorted(edges)


def cpdag_edge_list_to_directed_representative(
    cpdag_edges: Sequence[Edge],
    n: int,
    seed: int = 0,
) -> List[Edge]:
    """
    Convert a CPDAG edge list to one DAG representative.

    Preferred route:
        use cliquepicking's MecSampler.

    Fallback:
        orient undirected pairs from lower to higher index, keeping directed
        edges as they are. The fallback is not guaranteed for arbitrary CPDAGs,
        but works as an emergency path.
    """
    cpdag_edges = sorted((int(u), int(v)) for u, v in cpdag_edges)

    if len(cpdag_edges) == 0:
        return []

    if cp is not None:
        try:
            sampler = cp.MecSampler(cpdag_edges)
            return sorted((int(u), int(v)) for u, v in sampler.sample_dag())
        except Exception:
            pass

    edge_set = set(cpdag_edges)
    directed: set[Edge] = set()
    used_undirected: set[Tuple[int, int]] = set()

    for u, v in edge_set:
        if (v, u) in edge_set:
            pair = tuple(sorted((u, v)))
            if pair not in used_undirected:
                directed.add(pair)  # lower -> higher
                used_undirected.add(pair)
        else:
            directed.add((u, v))

    return sorted(directed)


def causaldag_to_edge_list(est_dag: Any) -> List[Edge]:
    """
    Convert a causaldag.DAG-like object to a sorted edge list.
    """
    if not hasattr(est_dag, "arcs"):
        raise TypeError("Expected a causaldag.DAG-like object with an .arcs attribute.")

    return sorted((int(u), int(v)) for u, v in est_dag.arcs)

def stack_training_data_with_targets(
    problem,
    end_round: int,
) -> Tuple[np.ndarray, List[ParentSet]]:
    """
    Return pooled training samples and their corresponding intervention targets.

    The first block is observational data, with empty intervention target.
    The second block is the interventional training stream up to end_round.
    """
    obs = problem.observational_data
    obs_targets = [tuple() for _ in range(obs.shape[0])]

    int_data = problem.intervention_samples[:end_round, :]
    int_targets = [
        canonical_target(problem.intervention_targets[t])
        for t in range(end_round)
    ]

    data = np.vstack([obs, int_data])
    targets = obs_targets + int_targets

    return data, targets


def fit_gaussian_models_for_point_dag(
    problem,
    dag_edges: Sequence[Edge],
    end_round: int,
    ridge_lambda: float = 1e-6,
    min_sigma2: float = 1e-6,
) -> Dict[Tuple[int, ParentSet], GaussianLocalModel]:
    """
    Fit one Gaussian local model per node for a fixed DAG.

    For node v, use all training samples where v was not intervened on.
    """
    n = problem.n
    parents = parents_from_dag_edges(n, dag_edges)

    data, targets = stack_training_data_with_targets(
        problem=problem,
        end_round=end_round,
    )

    models: Dict[Tuple[int, ParentSet], GaussianLocalModel] = {}

    for v in range(n):
        ps = tuple(sorted(parents[v]))

        usable_rows = [
            i for i, target in enumerate(targets)
            if v not in target
        ]

        if len(usable_rows) <= len(ps) + 1:
            raise ValueError(
                f"Not enough usable samples to fit node {v} with parents {ps}."
            )

        model = fit_gaussian_regression(
            data=data[usable_rows, :],
            v=v,
            parents=ps,
            ridge_lambda=ridge_lambda,
            min_sigma2=min_sigma2,
        )

        models[(v, ps)] = model

    return models


def point_dag_interventional_nll(
    dag_edges: Sequence[Edge],
    x: np.ndarray,
    intervention_target: Sequence[int],
    local_models: Dict[Tuple[int, ParentSet], GaussianLocalModel],
    n: int,
) -> float:
    """
    Held-out interventional NLL for a fixed DAG with fitted Gaussian conditionals.
    """
    parents = parents_from_dag_edges(n, dag_edges)
    target = set(intervention_target)

    loss = 0.0

    for v in range(n):
        if v in target:
            continue

        ps = tuple(sorted(parents[v]))
        model = local_models[(v, ps)]
        loss -= gaussian_conditional_log_prob(x=x, model=model)

    return float(loss)


@dataclass
class DiscoveryBaselineFit:
    name: str
    dag_edges: List[Edge]
    raw_output: Any
    metadata: Dict[str, Any]
    local_models: Optional[Dict[Tuple[int, ParentSet], GaussianLocalModel]] = None


@dataclass
class DiscoveryBaselineEvaluation:
    per_round: pd.DataFrame
    summary: pd.DataFrame
    metadata: Dict[str, Any]


def fit_gies_baseline(
    problem,
    end_round: int,
    min_samples_per_intervention_env: int = 2,
    representative_seed: int = 0,
    ridge_lambda: float = 1e-6,
    min_sigma2: float = 1e-6,
    debug: int = 0,
) -> DiscoveryBaselineFit:
    """
    Fit GIES on observational data plus the first end_round interventional samples.

    GIES returns a CPDAG adjacency matrix. For NLL evaluation, we choose one DAG
    representative from that CPDAG and fit Gaussian local conditionals on that
    representative.
    """
    try:
        import gies
    except ImportError as e:
        raise ImportError(
            "Could not import gies. Install it with: pip install gies"
        ) from e

    data_envs, targets_for_gies, non_obs_targets = build_environment_data_from_problem(
        problem=problem,
        end_round=end_round,
        min_samples_per_intervention_env=min_samples_per_intervention_env,
    )

    estimate_cpdag_adj, score = gies.fit_bic(
        data_envs,
        targets_for_gies,
        debug=debug,
    )

    cpdag_edges = adjacency_matrix_to_cpdag_edge_list(estimate_cpdag_adj)

    dag_edges = cpdag_edge_list_to_directed_representative(
        cpdag_edges=cpdag_edges,
        n=problem.n,
        seed=representative_seed,
    )

    local_models = fit_gaussian_models_for_point_dag(
        problem=problem,
        dag_edges=dag_edges,
        end_round=end_round,
        ridge_lambda=ridge_lambda,
        min_sigma2=min_sigma2,
    )

    return DiscoveryBaselineFit(
        name="GIES",
        dag_edges=dag_edges,
        raw_output={
            "estimate_cpdag_adj": estimate_cpdag_adj,
            "score": score,
            "cpdag_edges": cpdag_edges,
        },
        metadata={
            "end_round": end_round,
            "num_environments": len(data_envs),
            "intervention_targets": non_obs_targets,
            "gies_score": float(score),
            "note": "GIES returns a CPDAG; NLL is evaluated on one sampled DAG representative.",
        },
        local_models=local_models,
    )

def fit_igsp_baseline(
    problem,
    end_round: int,
    min_samples_per_intervention_env: int = 2,
    alpha: float = 1e-3,
    alpha_inv: float = 1e-3,
    depth: Optional[int] = 4,
    nruns: int = 5,
    initial_undirected: Optional[str] = "threshold",
    verbose: bool = False,
    ridge_lambda: float = 1e-6,
    min_sigma2: float = 1e-6,
) -> DiscoveryBaselineFit:
    """
    Fit known-target IGSP using CausalDAG.

    The output is a DAG, so no representative conversion is needed.
    """
    try:
        try:
            from causaldag import igsp
        except ImportError:
            from causaldag.structure_learning.dag.gsp import igsp

        try:
            from causaldag.utils.ci_tests import (
                gauss_ci_suffstat,
                gauss_ci_test,
                MemoizedCI_Tester,
            )
        except ImportError:
            from causaldag.utils.ci_tests import (
                partial_correlation_suffstat as gauss_ci_suffstat,
                partial_correlation_test as gauss_ci_test,
                MemoizedCI_Tester,
            )

        from causaldag.utils.invariance_tests import (
            gauss_invariance_suffstat,
            gauss_invariance_test,
            MemoizedInvarianceTester,
        )

    except ImportError as e:
        raise ImportError(
            "Could not import CausalDAG IGSP utilities. Install with: pip install causaldag"
        ) from e

    data_envs, targets_for_gies, non_obs_targets = build_environment_data_from_problem(
        problem=problem,
        end_round=end_round,
        min_samples_per_intervention_env=min_samples_per_intervention_env,
    )

    obs_samples = data_envs[0]
    iv_samples_list = data_envs[1:]

    # For IGSP, setting_list refers to the non-observational settings.
    setting_list = [
        {"interventions": set(target)}
        for target in non_obs_targets
    ]

    obs_suffstat = gauss_ci_suffstat(obs_samples)
    invariance_suffstat = gauss_invariance_suffstat(
        obs_samples,
        iv_samples_list,
    )

    ci_tester = MemoizedCI_Tester(
        gauss_ci_test,
        obs_suffstat,
        alpha=alpha,
    )

    invariance_tester = MemoizedInvarianceTester(
        gauss_invariance_test,
        invariance_suffstat,
        alpha=alpha_inv,
    )

    nodes = set(range(problem.n))

    est_dag = igsp(
        setting_list=setting_list,
        nodes=nodes,
        ci_tester=ci_tester,
        invariance_tester=invariance_tester,
        depth=depth,
        nruns=nruns,
        initial_undirected=initial_undirected,
        verbose=verbose,
    )

    dag_edges = causaldag_to_edge_list(est_dag)

    local_models = fit_gaussian_models_for_point_dag(
        problem=problem,
        dag_edges=dag_edges,
        end_round=end_round,
        ridge_lambda=ridge_lambda,
        min_sigma2=min_sigma2,
    )

    return DiscoveryBaselineFit(
        name="IGSP",
        dag_edges=dag_edges,
        raw_output={
            "est_dag": est_dag,
        },
        metadata={
            "end_round": end_round,
            "num_environments": len(data_envs),
            "intervention_targets": non_obs_targets,
            "alpha": alpha,
            "alpha_inv": alpha_inv,
            "depth": depth,
            "nruns": nruns,
            "initial_undirected": initial_undirected,
        },
        local_models=local_models,
    )

def evaluate_discovery_baseline_fit(
    problem,
    fit: DiscoveryBaselineFit,
    start_round: int,
    end_round: int,
) -> DiscoveryBaselineEvaluation:
    """
    Evaluate a fitted GIES/IGSP-style point DAG on held-out interventional data.
    """
    if fit.local_models is None:
        raise ValueError("fit.local_models is None. Fit Gaussian conditionals first.")

    rows = []

    for t in range(start_round, end_round):
        x_t = problem.intervention_samples[t]
        I_t = canonical_target(problem.intervention_targets[t])
        num_scored_nodes = problem.n - len(I_t)

        nll = point_dag_interventional_nll(
            dag_edges=fit.dag_edges,
            x=x_t,
            intervention_target=I_t,
            local_models=fit.local_models,
            n=problem.n,
        )

        rows.append(
            {
                "round": t,
                "method": fit.name,
                "nll": nll,
                "num_scored_nodes": num_scored_nodes,
                "nll_per_node": nll / num_scored_nodes,
                "intervention_target": I_t,
            }
        )

    per_round = pd.DataFrame(rows)

    summary = pd.DataFrame(
        [
            {
                "method": fit.name,
                "mean_nll": float(per_round["nll"].mean()),
                "mean_nll_per_node": float(per_round["nll_per_node"].mean()),
                "total_nll": float(per_round["nll"].sum()),
                "num_eval_rounds": int(len(per_round)),
                "num_edges": int(len(fit.dag_edges)),
            }
        ]
    )

    return DiscoveryBaselineEvaluation(
        per_round=per_round,
        summary=summary,
        metadata={
            **fit.metadata,
            "method": fit.name,
            "dag_edges": fit.dag_edges,
            "start_round": start_round,
            "end_round": end_round,
        },
    )


def evaluate_gies_and_igsp_at_checkpoint(
    problem,
    train_rounds: int,
    test_start_round: int,
    test_end_round: int,
    run_gies: bool = True,
    run_igsp: bool = True,
    min_samples_per_intervention_env: int = 2,
    show_progress: bool = True,
    gies_debug: int = 0,
    igsp_alpha: float = 1e-3,
    igsp_alpha_inv: float = 1e-3,
    igsp_depth: Optional[int] = 4,
    igsp_nruns: int = 5,
) -> Tuple[pd.DataFrame, Dict[str, DiscoveryBaselineFit], Dict[str, DiscoveryBaselineEvaluation]]:
    """
    Fit/evaluate GIES and IGSP at a single checkpoint.
    """
    fits: Dict[str, DiscoveryBaselineFit] = {}
    evals: Dict[str, DiscoveryBaselineEvaluation] = {}

    tasks = []

    if run_gies:
        tasks.append("GIES")
    if run_igsp:
        tasks.append("IGSP")

    iterator = tasks
    if show_progress:
        iterator = tqdm(tasks, desc=f"Discovery baselines at T={train_rounds}")

    for method in iterator:
        if method == "GIES":
            fit = fit_gies_baseline(
                problem=problem,
                end_round=train_rounds,
                min_samples_per_intervention_env=min_samples_per_intervention_env,
                debug=gies_debug,
            )

        elif method == "IGSP":
            fit = fit_igsp_baseline(
                problem=problem,
                end_round=train_rounds,
                min_samples_per_intervention_env=min_samples_per_intervention_env,
                alpha=igsp_alpha,
                alpha_inv=igsp_alpha_inv,
                depth=igsp_depth,
                nruns=igsp_nruns,
            )

        else:
            raise RuntimeError(f"Unknown method: {method}")

        evaluation = evaluate_discovery_baseline_fit(
            problem=problem,
            fit=fit,
            start_round=test_start_round,
            end_round=test_end_round,
        )

        fits[method] = fit
        evals[method] = evaluation

    summary = pd.concat(
        [evaluation.summary for evaluation in evals.values()],
        ignore_index=True,
    )

    summary.insert(0, "train_rounds", train_rounds)

    return summary, fits, evals


def evaluate_gies_and_igsp_over_checkpoints(
    problem,
    checkpoints: Sequence[int],
    test_start_round: int,
    test_end_round: int,
    run_gies: bool = True,
    run_igsp: bool = True,
    min_samples_per_intervention_env: int = 2,
    show_progress: bool = True,
    **kwargs,
) -> Tuple[pd.DataFrame, Dict[int, Dict[str, DiscoveryBaselineFit]], Dict[int, Dict[str, DiscoveryBaselineEvaluation]]]:
    """
    Evaluate GIES/IGSP over multiple interventional-sample budgets.
    """
    all_summaries = []
    all_fits: Dict[int, Dict[str, DiscoveryBaselineFit]] = {}
    all_evals: Dict[int, Dict[str, DiscoveryBaselineEvaluation]] = {}

    iterator = checkpoints

    if show_progress:
        iterator = tqdm(checkpoints, desc="Baseline checkpoints")

    for T in iterator:
        summary_T, fits_T, evals_T = evaluate_gies_and_igsp_at_checkpoint(
            problem=problem,
            train_rounds=T,
            test_start_round=test_start_round,
            test_end_round=test_end_round,
            run_gies=run_gies,
            run_igsp=run_igsp,
            min_samples_per_intervention_env=min_samples_per_intervention_env,
            show_progress=show_progress,
            **kwargs,
        )

        all_summaries.append(summary_T)
        all_fits[T] = fits_T
        all_evals[T] = evals_T

    summary = pd.concat(all_summaries, ignore_index=True)

    return summary, all_fits, all_evals

