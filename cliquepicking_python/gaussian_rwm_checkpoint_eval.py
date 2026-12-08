from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import cliquepicking as cp

try:
    from tqdm import tqdm
except Exception:
    def tqdm(iterable=None, *args, **kwargs):
        return iterable

from synthetic_binary_bn import Edge, ParentSet, parents_from_dag_edges

from er_graph_gaussian_bn import (
    GaussianOnlineProblem,
    initial_local_log_weights_gaussian,
    local_log_weights_to_entries,
    interventional_log_loss_for_dag_gaussian_problem,
    update_local_log_weights_gaussian_in_place,
)


# ---------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------


@dataclass
class GaussianRWMCheckpointRun:
    checkpoints: List[int]
    checkpoint_local_log_weights: Dict[int, Dict[Tuple[int, ParentSet], float]]
    sampled_losses: np.ndarray
    cumulative_sampled_losses: np.ndarray
    sampled_dags: List[List[Edge]]
    log_partitions: np.ndarray
    metadata: Dict[str, Any]


@dataclass
class PredictiveEvaluation:
    per_round: pd.DataFrame
    summary: pd.DataFrame
    metadata: Dict[str, Any]


@dataclass
class GaussianRWMCheckpointEvaluation:
    summary: pd.DataFrame
    evals_by_checkpoint: Dict[int, PredictiveEvaluation]
    metadata: Dict[str, Any]


# ---------------------------------------------------------------------
# Numeric helpers
# ---------------------------------------------------------------------


def canonical_dag(dag_edges: Sequence[Edge]) -> Tuple[Edge, ...]:
    return tuple(sorted((int(u), int(v)) for u, v in dag_edges))


def _canonical_parent_set(parents: Sequence[int]) -> ParentSet:
    return tuple(sorted(int(p) for p in parents))


def _logmeanexp(values: np.ndarray) -> float:
    values = np.asarray(values, dtype=float)

    if len(values) == 0:
        return float("-inf")

    m = float(np.max(values))

    if not np.isfinite(m):
        return m

    return float(m + math.log(np.mean(np.exp(values - m))))


def _mixture_nll_from_component_nlls(component_nlls: np.ndarray) -> float:
    """
    Given NLLs L_m = -log p_m(x), return:

        -log mean_m p_m(x)
        = -log mean_m exp(-L_m).
    """
    component_nlls = np.asarray(component_nlls, dtype=float)
    return -_logmeanexp(-component_nlls)


def _num_scored_nodes(problem: GaussianOnlineProblem, intervention_target: Sequence[int]) -> int:
    return int(problem.n - len(set(int(v) for v in intervention_target)))


def _log_weight_of_dag(
    dag_edges: Sequence[Edge],
    local_log_weights: Dict[Tuple[int, ParentSet], float],
    n: int,
) -> float:
    parents = parents_from_dag_edges(n, dag_edges)

    total = 0.0

    for v in range(n):
        ps = _canonical_parent_set(parents[v])
        key = (v, ps)

        if key not in local_log_weights:
            return float("-inf")

        total += float(local_log_weights[key])

    return total


# ---------------------------------------------------------------------
# Sampling helpers
# ---------------------------------------------------------------------


def sample_weighted_dags_from_problem(
    problem: GaussianOnlineProblem,
    local_log_weights: Dict[Tuple[int, ParentSet], float],
    max_indegree: int,
    num_dag_samples: int,
    default_log_score: Optional[float] = None,
    show_progress: bool = True,
    desc: str = "Sample weighted DAGs",
) -> List[List[Edge]]:
    entries = local_log_weights_to_entries(local_log_weights)

    sampler = cp.WeightedMecSampler(
        problem.cpdag_edges,
        entries,
        max_indegree=max_indegree,
        num_vertices=problem.n,
        default_log_score=default_log_score,
    )

    out: List[List[Edge]] = []

    iterator = range(num_dag_samples)

    if show_progress:
        iterator = tqdm(iterator, desc=desc)

    for _ in iterator:
        out.append(list(sampler.sample_dag()))

    return out


def sample_uniform_mec_dags_from_problem(
    problem: GaussianOnlineProblem,
    max_indegree: int,
    num_dag_samples: int,
    default_log_score: Optional[float] = None,
    show_progress: bool = True,
    desc: str = "Sample uniform MEC DAGs",
) -> List[List[Edge]]:
    zero_weights = initial_local_log_weights_gaussian(problem=problem)

    return sample_weighted_dags_from_problem(
        problem=problem,
        local_log_weights=zero_weights,
        max_indegree=max_indegree,
        num_dag_samples=num_dag_samples,
        default_log_score=default_log_score,
        show_progress=show_progress,
        desc=desc,
    )


def choose_sampled_map_dag(
    sampled_dags: Sequence[Sequence[Edge]],
    local_log_weights: Dict[Tuple[int, ParentSet], float],
    n: int,
) -> List[Edge]:
    """
    Choose the highest-weight DAG among sampled posterior DAGs.
    """
    if len(sampled_dags) == 0:
        raise ValueError("sampled_dags is empty.")

    best_dag = list(sampled_dags[0])
    best_log_w = float("-inf")

    for dag in sampled_dags:
        log_w = _log_weight_of_dag(
            dag_edges=dag,
            local_log_weights=local_log_weights,
            n=n,
        )

        if log_w > best_log_w:
            best_log_w = log_w
            best_dag = list(dag)

    return best_dag


# ---------------------------------------------------------------------
# Online checkpoint runner
# ---------------------------------------------------------------------


def run_gaussian_rwm_with_checkpoints(
    problem: GaussianOnlineProblem,
    max_indegree: int,
    checkpoints: Sequence[int],
    eta: float = 1.0,
    default_log_score: Optional[float] = None,
    show_progress: bool = True,
) -> GaussianRWMCheckpointRun:
    """
    Run Gaussian RWM once and save local-log-weight snapshots at checkpoints.

    Convention:
        checkpoint T means after processing rounds 0, ..., T-1.
        checkpoint 0 is the initial prior.
    """
    checkpoints = sorted(set(int(T) for T in checkpoints))

    if len(checkpoints) == 0:
        raise ValueError("checkpoints must be non-empty.")

    if checkpoints[0] < 0:
        raise ValueError("checkpoints must be non-negative.")

    max_checkpoint = max(checkpoints)

    if max_checkpoint > len(problem.intervention_targets):
        raise ValueError(
            "The largest checkpoint exceeds the available intervention stream."
        )

    checkpoint_set = set(checkpoints)

    local_log_weights = initial_local_log_weights_gaussian(problem=problem)

    checkpoint_local_log_weights: Dict[int, Dict[Tuple[int, ParentSet], float]] = {}

    if 0 in checkpoint_set:
        checkpoint_local_log_weights[0] = dict(local_log_weights)

    sampled_losses = np.zeros(max_checkpoint, dtype=float)
    cumulative_sampled_losses = np.zeros(max_checkpoint, dtype=float)
    log_partitions = np.zeros(max_checkpoint, dtype=float)
    sampled_dags: List[List[Edge]] = []

    cumulative = 0.0

    iterator = range(max_checkpoint)

    if show_progress:
        iterator = tqdm(iterator, desc="Gaussian RWM checkpoint run")

    for t in iterator:
        entries = local_log_weights_to_entries(local_log_weights)

        sampler = cp.WeightedMecSampler(
            problem.cpdag_edges,
            entries,
            max_indegree=max_indegree,
            num_vertices=problem.n,
            default_log_score=default_log_score,
        )

        log_partitions[t] = float(sampler.log_partition())

        dag_t = list(sampler.sample_dag())
        sampled_dags.append(dag_t)

        x_t = problem.intervention_samples[t]
        I_t = problem.intervention_targets[t]

        loss_t = interventional_log_loss_for_dag_gaussian_problem(
            problem=problem,
            dag_edges=dag_t,
            x=x_t,
            intervention_target=I_t,
        )

        sampled_losses[t] = loss_t
        cumulative += loss_t
        cumulative_sampled_losses[t] = cumulative

        update_local_log_weights_gaussian_in_place(
            local_log_weights=local_log_weights,
            x=x_t,
            intervention_target=I_t,
            problem=problem,
            eta=eta,
        )

        T_after_update = t + 1

        if T_after_update in checkpoint_set:
            checkpoint_local_log_weights[T_after_update] = dict(local_log_weights)

    missing = sorted(checkpoint_set - set(checkpoint_local_log_weights))

    if missing:
        raise RuntimeError(f"Failed to save checkpoint snapshots: {missing}")

    return GaussianRWMCheckpointRun(
        checkpoints=checkpoints,
        checkpoint_local_log_weights=checkpoint_local_log_weights,
        sampled_losses=sampled_losses,
        cumulative_sampled_losses=cumulative_sampled_losses,
        sampled_dags=sampled_dags,
        log_partitions=log_partitions,
        metadata={
            "eta": eta,
            "max_indegree": max_indegree,
            "default_log_score": default_log_score,
            "max_checkpoint": max_checkpoint,
        },
    )


# ---------------------------------------------------------------------
# Predictive evaluation
# ---------------------------------------------------------------------


def evaluate_predictive_nll_from_dag_samples(
    problem: GaussianOnlineProblem,
    posterior_dag_samples: Sequence[Sequence[Edge]],
    sampled_map_dag: Sequence[Edge],
    scorer: Callable[[Sequence[Edge], np.ndarray, Sequence[int]], float],
    start_round: int,
    end_round: int,
    uniform_dag_samples: Optional[Sequence[Sequence[Edge]]] = None,
    show_progress: bool = True,
) -> PredictiveEvaluation:
    """
    Evaluate posterior mixture, expected-DAG, sampled-MAP, uniform-MEC, and
    true-DAG predictors on held-out interventional rounds.
    """
    start_round = int(start_round)
    end_round = int(end_round)

    if end_round <= start_round:
        raise ValueError("end_round must be larger than start_round.")

    if end_round > len(problem.intervention_targets):
        raise ValueError("end_round exceeds available intervention stream length.")

    posterior_dag_samples = [list(dag) for dag in posterior_dag_samples]

    if len(posterior_dag_samples) == 0:
        raise ValueError("posterior_dag_samples must be non-empty.")

    if uniform_dag_samples is not None:
        uniform_dag_samples = [list(dag) for dag in uniform_dag_samples]

        if len(uniform_dag_samples) == 0:
            raise ValueError("uniform_dag_samples was supplied but is empty.")

    rows: List[Dict[str, Any]] = []

    iterator = range(start_round, end_round)

    if show_progress:
        iterator = tqdm(iterator, desc="Held-out predictive NLL")

    for t in iterator:
        x_t = problem.intervention_samples[t]
        I_t = problem.intervention_targets[t]
        n_scored = _num_scored_nodes(problem, I_t)

        posterior_nlls = np.asarray(
            [
                scorer(dag, x_t, I_t)
                for dag in posterior_dag_samples
            ],
            dtype=float,
        )

        posterior_mixture_nll = _mixture_nll_from_component_nlls(posterior_nlls)
        posterior_expected_nll = float(np.mean(posterior_nlls))

        sampled_map_nll = float(
            scorer(sampled_map_dag, x_t, I_t)
        )

        true_dag_nll = float(
            scorer(problem.true_dag_edges, x_t, I_t)
        )

        row: Dict[str, Any] = {
            "round": t,
            "num_scored_nodes": n_scored,

            "posterior_mixture_nll_mc": posterior_mixture_nll,
            "posterior_mixture_nll_per_node_mc": posterior_mixture_nll / n_scored,

            "posterior_expected_dag_nll_mc": posterior_expected_nll,
            "posterior_expected_dag_nll_per_node_mc": posterior_expected_nll / n_scored,

            "sampled_map_nll": sampled_map_nll,
            "sampled_map_nll_per_node": sampled_map_nll / n_scored,

            "true_dag_nll": true_dag_nll,
            "true_dag_nll_per_node": true_dag_nll / n_scored,
        }

        if uniform_dag_samples is not None:
            uniform_nlls = np.asarray(
                [
                    scorer(dag, x_t, I_t)
                    for dag in uniform_dag_samples
                ],
                dtype=float,
            )

            uniform_mixture_nll = _mixture_nll_from_component_nlls(uniform_nlls)
            uniform_expected_nll = float(np.mean(uniform_nlls))

            row.update(
                {
                    "uniform_mec_mixture_nll_mc": uniform_mixture_nll,
                    "uniform_mec_mixture_nll_per_node_mc": uniform_mixture_nll / n_scored,

                    "uniform_mec_expected_nll_mc": uniform_expected_nll,
                    "uniform_mec_expected_nll_per_node_mc": uniform_expected_nll / n_scored,
                }
            )

        rows.append(row)

    per_round = pd.DataFrame(rows)

    summary_rows: List[Dict[str, Any]] = []

    def add_summary(
        predictor: str,
        method: str,
        nll_col: str,
        nll_per_node_col: str,
    ) -> None:
        summary_rows.append(
            {
                "predictor": predictor,
                "method": method,
                "mean_nll": float(per_round[nll_col].mean()),
                "mean_nll_per_node": float(per_round[nll_per_node_col].mean()),
                "total_nll": float(per_round[nll_col].sum()),
                "num_eval_rounds": int(len(per_round)),
            }
        )

    add_summary(
        predictor="posterior_mixture_mc",
        method="RWM posterior mixture",
        nll_col="posterior_mixture_nll_mc",
        nll_per_node_col="posterior_mixture_nll_per_node_mc",
    )

    add_summary(
        predictor="posterior_expected_dag_mc",
        method="RWM expected DAG",
        nll_col="posterior_expected_dag_nll_mc",
        nll_per_node_col="posterior_expected_dag_nll_per_node_mc",
    )

    add_summary(
        predictor="sampled_map_dag",
        method="RWM sampled MAP DAG",
        nll_col="sampled_map_nll",
        nll_per_node_col="sampled_map_nll_per_node",
    )

    add_summary(
        predictor="true_dag_oracle",
        method="True DAG oracle",
        nll_col="true_dag_nll",
        nll_per_node_col="true_dag_nll_per_node",
    )

    if uniform_dag_samples is not None:
        add_summary(
            predictor="uniform_mec_mixture_mc",
            method="Uniform MEC mixture",
            nll_col="uniform_mec_mixture_nll_mc",
            nll_per_node_col="uniform_mec_mixture_nll_per_node_mc",
        )

        add_summary(
            predictor="uniform_mec_expected_mc",
            method="Uniform MEC expected DAG",
            nll_col="uniform_mec_expected_nll_mc",
            nll_per_node_col="uniform_mec_expected_nll_per_node_mc",
        )

    summary = pd.DataFrame(summary_rows)

    return PredictiveEvaluation(
        per_round=per_round,
        summary=summary,
        metadata={
            "start_round": start_round,
            "end_round": end_round,
            "num_posterior_dag_samples": len(posterior_dag_samples),
            "num_uniform_dag_samples": (
                None if uniform_dag_samples is None else len(uniform_dag_samples)
            ),
        },
    )


def evaluate_gaussian_rwm_checkpoints(
    problem: GaussianOnlineProblem,
    checkpoint_run: GaussianRWMCheckpointRun,
    max_indegree: int,
    scorer: Callable[[Sequence[Edge], np.ndarray, Sequence[int]], float],
    test_start_round: int,
    test_end_round: int,
    num_posterior_dag_samples: int = 5_000,
    num_uniform_dag_samples: int = 5_000,
    default_log_score: Optional[float] = None,
    include_uniform_baseline: bool = True,
    show_progress: bool = True,
) -> GaussianRWMCheckpointEvaluation:
    """
    Evaluate RWM posterior predictors at each saved checkpoint.
    """
    evals_by_checkpoint: Dict[int, PredictiveEvaluation] = {}
    all_summaries: List[pd.DataFrame] = []

    uniform_dag_samples: Optional[List[List[Edge]]] = None

    if include_uniform_baseline:
        uniform_dag_samples = sample_uniform_mec_dags_from_problem(
            problem=problem,
            max_indegree=max_indegree,
            num_dag_samples=num_uniform_dag_samples,
            default_log_score=default_log_score,
            show_progress=show_progress,
            desc="Sample uniform MEC DAGs once",
        )

    checkpoints = list(checkpoint_run.checkpoints)

    iterator = checkpoints

    if show_progress:
        iterator = tqdm(iterator, desc="Evaluate RWM checkpoints")

    for T in iterator:
        if T not in checkpoint_run.checkpoint_local_log_weights:
            raise KeyError(f"No saved checkpoint local weights for T={T}.")

        local_weights_T = checkpoint_run.checkpoint_local_log_weights[T]

        posterior_dags_T = sample_weighted_dags_from_problem(
            problem=problem,
            local_log_weights=local_weights_T,
            max_indegree=max_indegree,
            num_dag_samples=num_posterior_dag_samples,
            default_log_score=default_log_score,
            show_progress=show_progress,
            desc=f"Sample posterior DAGs at T={T}",
        )

        sampled_map_dag_T = choose_sampled_map_dag(
            sampled_dags=posterior_dags_T,
            local_log_weights=local_weights_T,
            n=problem.n,
        )

        eval_T = evaluate_predictive_nll_from_dag_samples(
            problem=problem,
            posterior_dag_samples=posterior_dags_T,
            sampled_map_dag=sampled_map_dag_T,
            scorer=scorer,
            start_round=test_start_round,
            end_round=test_end_round,
            uniform_dag_samples=uniform_dag_samples,
            show_progress=show_progress,
        )

        summary_T = eval_T.summary.copy()
        summary_T.insert(0, "train_rounds", int(T))

        all_summaries.append(summary_T)
        evals_by_checkpoint[int(T)] = eval_T

    summary = pd.concat(all_summaries, ignore_index=True)

    return GaussianRWMCheckpointEvaluation(
        summary=summary,
        evals_by_checkpoint=evals_by_checkpoint,
        metadata={
            "max_indegree": max_indegree,
            "test_start_round": test_start_round,
            "test_end_round": test_end_round,
            "num_posterior_dag_samples": num_posterior_dag_samples,
            "num_uniform_dag_samples": (
                num_uniform_dag_samples if include_uniform_baseline else None
            ),
            "include_uniform_baseline": include_uniform_baseline,
        },
    )


# ---------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------


def plot_checkpoint_nll_curve(
    summary: pd.DataFrame,
    methods: Optional[Sequence[str]] = None,
    title: str = "Held-out interventional NLL by checkpoint",
    y_col: str = "mean_nll_per_node",
) -> None:
    """
    Plot mean held-out NLL per scored node as a function of training checkpoint.
    """
    df = summary.copy()

    if methods is not None:
        methods = list(methods)
        df = df[df["method"].isin(methods)]

    plt.figure(figsize=(8.0, 4.8))

    for method, df_method in df.groupby("method"):
        df_method = df_method.sort_values("train_rounds")

        plt.plot(
            df_method["train_rounds"],
            df_method[y_col],
            marker="o",
            label=method,
        )

    plt.xlabel("Interventional training samples")
    plt.ylabel("Held-out NLL per scored node")
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.show()