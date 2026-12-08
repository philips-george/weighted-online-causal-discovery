from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple

import math
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import cliquepicking as cp

try:
    from tqdm.auto import tqdm
except ImportError:
    def tqdm(iterable=None, *args, **kwargs):
        return iterable


Edge = Tuple[int, int]
DAG = Tuple[Edge, ...]
LossScorer = Callable[[Sequence[Edge], Any, Sequence[int]], float]


# ---------------------------------------------------------------------
# Generic utilities
# ---------------------------------------------------------------------

def canonical_dag(dag_edges: Iterable[Edge]) -> DAG:
    return tuple(sorted((int(u), int(v)) for u, v in dag_edges))


def parents_from_dag_edges(n: int, dag_edges: Sequence[Edge]) -> List[Tuple[int, ...]]:
    parents = [[] for _ in range(n)]
    for u, v in dag_edges:
        parents[int(v)].append(int(u))
    return [tuple(sorted(p)) for p in parents]


def logsumexp(xs: Sequence[float]) -> float:
    xs = np.asarray(xs, dtype=float)
    if xs.size == 0:
        return -math.inf

    m = float(np.max(xs))
    if not math.isfinite(m):
        return -math.inf

    return m + math.log(float(np.sum(np.exp(xs - m))))


def logmeanexp(xs: Sequence[float]) -> float:
    xs = np.asarray(xs, dtype=float)
    if xs.size == 0:
        return -math.inf
    return logsumexp(xs) - math.log(xs.size)


def get_round_range(problem, start_round: int = 0, end_round: Optional[int] = None) -> range:
    T_available = len(problem.intervention_samples)

    if end_round is None:
        end_round = T_available

    if start_round < 0 or end_round > T_available or start_round >= end_round:
        raise ValueError(
            f"Invalid round range: start_round={start_round}, "
            f"end_round={end_round}, available={T_available}"
        )

    return range(start_round, end_round)


def num_scored_nodes(problem, t: int) -> int:
    return int(problem.n - len(problem.intervention_targets[t]))


def sample_from_sampler(
    sampler,
    num_dag_samples: int,
    deduplicate: bool = False,
    show_progress: bool = True,
    desc: str = "Sampling DAGs",
) -> List[DAG]:
    """
    Sample DAGs from a sampler object with method sample_dag().

    If deduplicate=False, multiplicities are preserved. This is what we want
    for Monte Carlo expectations.

    If deduplicate=True, duplicate DAGs are removed. This is useful for building
    a candidate pool for an approximate MAP or hindsight comparator.
    """
    iterator = range(num_dag_samples)

    if show_progress:
        iterator = tqdm(iterator, desc=desc)

    dags = [canonical_dag(sampler.sample_dag()) for _ in iterator]

    if deduplicate:
        dags = sorted(set(dags))

    return dags

def sample_uniform_mec_dags(
    cpdag_edges: Sequence[Edge],
    num_dag_samples: int,
    deduplicate: bool = False,
    show_progress: bool = True,
    desc: str = "Sampling uniform MEC DAGs",
) -> List[DAG]:
    sampler = cp.MecSampler(list(cpdag_edges))
    return sample_from_sampler(
        sampler=sampler,
        num_dag_samples=num_dag_samples,
        deduplicate=deduplicate,
        show_progress=show_progress,
        desc=desc,
    )


def local_log_weights_to_entries(local_log_weights) -> List[Tuple[int, Tuple[int, ...], float]]:
    return [
        (int(v), tuple(int(p) for p in ps), float(log_w))
        for (v, ps), log_w in local_log_weights.items()
    ]


def make_weighted_sampler(
    problem,
    local_log_weights,
    max_indegree: int,
    default_log_score: Optional[float] = None,
):
    entries = local_log_weights_to_entries(local_log_weights)

    return cp.WeightedMecSampler(
        problem.cpdag_edges,
        entries,
        max_indegree=max_indegree,
        num_vertices=problem.n,
        default_log_score=default_log_score,
    )


def sample_weighted_posterior_dags(
    problem,
    local_log_weights,
    max_indegree: int,
    num_dag_samples: int,
    default_log_score: Optional[float] = None,
    deduplicate: bool = False,
    show_progress: bool = True,
    desc: str = "Sampling weighted posterior DAGs",
) -> List[DAG]:
    sampler = make_weighted_sampler(
        problem=problem,
        local_log_weights=local_log_weights,
        max_indegree=max_indegree,
        default_log_score=default_log_score,
    )

    return sample_from_sampler(
        sampler=sampler,
        num_dag_samples=num_dag_samples,
        deduplicate=deduplicate,
        show_progress=show_progress,
        desc=desc,
    )


def log_weight_of_dag(
    dag_edges: Sequence[Edge],
    local_log_weights: Dict[Tuple[int, Tuple[int, ...]], float],
    n: int,
    default_log_score: Optional[float] = None,
) -> float:
    """
    Used only to pick an approximate MAP DAG from a sampled candidate set.
    No enumeration is required.
    """
    parents = parents_from_dag_edges(n, dag_edges)

    total = 0.0

    for v in range(n):
        ps = tuple(sorted(parents[v]))
        key = (v, ps)

        if key in local_log_weights:
            total += float(local_log_weights[key])
        elif default_log_score is not None:
            total += float(default_log_score)
        else:
            return -math.inf

    return total


def estimate_mc_se(values: Sequence[float]) -> float:
    """
    Standard error of a Monte Carlo sample mean.
    """
    values = np.asarray(values, dtype=float)
    if values.size <= 1:
        return math.nan
    return float(np.std(values, ddof=1) / math.sqrt(values.size))


@dataclass
class OnlineLearningMetricsMC:
    per_round: pd.DataFrame
    summary: pd.DataFrame
    metadata: Dict[str, Any]


def compute_online_learning_metrics_mc(
    problem,
    algorithm_losses: Sequence[float],
    scorer: LossScorer,
    algorithm_name: str = "algorithm",
    start_round: int = 0,
    end_round: Optional[int] = None,
    num_uniform_dags_for_expected_loss: int = 1000,
    num_candidate_dags_for_hindsight: int = 5000,
    extra_candidate_dags: Optional[Sequence[Sequence[Edge]]] = None,
    include_true_dag_in_candidate_pool: bool = True,
    show_progress: bool = True,
) -> OnlineLearningMetricsMC:
    """
    Sampling-based online metrics.

    Computes:
        - algorithm cumulative NLL;
        - uniform-MEC expected NLL, estimated by uniform DAG samples;
        - regret to best fixed DAG in a sampled candidate pool;
        - true-DAG oracle curve, if available.

    No DAG enumeration is used.
    """
    rounds = list(get_round_range(problem, start_round, end_round))
    T = len(rounds)

    algorithm_losses = np.asarray(algorithm_losses, dtype=float)

    if len(algorithm_losses) != T:
        raise ValueError(
            f"algorithm_losses has length {len(algorithm_losses)}, but the "
            f"requested round range has length {T}."
        )

    # Uniform DAG samples for estimating E_{D uniform in MEC}[loss_t(D)].
    uniform_dags_for_expected = sample_uniform_mec_dags(
        cpdag_edges=problem.cpdag_edges,
        num_dag_samples=num_uniform_dags_for_expected_loss,
        deduplicate=False,
        show_progress=show_progress,
        desc="Sampling uniform DAGs for expected-loss baseline",
    )
    # Candidate pool for approximate best-fixed-in-hindsight.
    candidate_dags = sample_uniform_mec_dags(
        cpdag_edges=problem.cpdag_edges,
        num_dag_samples=num_candidate_dags_for_hindsight,
        deduplicate=True,
        show_progress=show_progress,
        desc="Sampling candidate DAGs for hindsight comparator",
    )

    if extra_candidate_dags is not None:
        candidate_dags.extend(canonical_dag(d) for d in extra_candidate_dags)

    true_dag = None
    if (
        include_true_dag_in_candidate_pool
        and hasattr(problem, "true_dag_edges")
        and problem.true_dag_edges is not None
    ):
        true_dag = canonical_dag(problem.true_dag_edges)
        candidate_dags.append(true_dag)

    candidate_dags = sorted(set(candidate_dags))

    # Compute approximate uniform expected loss per round.
    uniform_expected_losses = []

    # Compute cumulative losses for candidate-pool DAGs.
    candidate_total_losses = np.zeros(len(candidate_dags), dtype=float)
    candidate_losses_by_round = np.zeros((T, len(candidate_dags)), dtype=float)

    true_dag_losses = [] if true_dag is not None else None

    round_iterator = enumerate(rounds)

    if show_progress:
        round_iterator = tqdm(
            round_iterator,
            total=T,
            desc="Computing online metrics",
        )

    for local_t, global_t in round_iterator:
        x_t = problem.intervention_samples[global_t]
        I_t = problem.intervention_targets[global_t]

        uniform_losses_t = np.array(
            [scorer(d, x_t, I_t) for d in uniform_dags_for_expected],
            dtype=float,
        )
        uniform_expected_losses.append(float(np.mean(uniform_losses_t)))

        for j, dag in enumerate(candidate_dags):
            loss = scorer(dag, x_t, I_t)
            candidate_losses_by_round[local_t, j] = loss
            candidate_total_losses[j] += loss

        if true_dag is not None:
            true_dag_losses.append(scorer(true_dag, x_t, I_t))

    uniform_expected_losses = np.asarray(uniform_expected_losses, dtype=float)

    best_idx = int(np.argmin(candidate_total_losses))
    best_fixed_dag = candidate_dags[best_idx]
    best_fixed_losses = candidate_losses_by_round[:, best_idx]

    scored_nodes = np.array(
        [num_scored_nodes(problem, t) for t in rounds],
        dtype=float,
    )

    cumulative_algorithm = np.cumsum(algorithm_losses)
    cumulative_best_fixed = np.cumsum(best_fixed_losses)
    cumulative_uniform = np.cumsum(uniform_expected_losses)
    cumulative_regret = cumulative_algorithm - cumulative_best_fixed

    data = {
        "round": rounds,
        "algorithm_nll": algorithm_losses,
        "best_fixed_pool_nll": best_fixed_losses,
        "uniform_mec_expected_nll_mc": uniform_expected_losses,
        "num_scored_nodes": scored_nodes,
        "algorithm_nll_per_node": algorithm_losses / scored_nodes,
        "best_fixed_pool_nll_per_node": best_fixed_losses / scored_nodes,
        "uniform_mec_expected_nll_per_node_mc": uniform_expected_losses / scored_nodes,
        "algorithm_cumulative_nll": cumulative_algorithm,
        "best_fixed_pool_cumulative_nll": cumulative_best_fixed,
        "uniform_mec_expected_cumulative_nll_mc": cumulative_uniform,
        "cumulative_regret_to_best_fixed_pool": cumulative_regret,
        "average_regret_to_best_fixed_pool": cumulative_regret / np.arange(1, T + 1),
        "algorithm_running_avg_nll": cumulative_algorithm / np.arange(1, T + 1),
        "best_fixed_pool_running_avg_nll": cumulative_best_fixed / np.arange(1, T + 1),
        "uniform_mec_expected_running_avg_nll_mc": cumulative_uniform / np.arange(1, T + 1),
    }

    if true_dag_losses is not None:
        true_dag_losses = np.asarray(true_dag_losses, dtype=float)
        data["true_dag_nll"] = true_dag_losses
        data["true_dag_nll_per_node"] = true_dag_losses / scored_nodes
        data["true_dag_cumulative_nll"] = np.cumsum(true_dag_losses)
        data["true_dag_running_avg_nll"] = np.cumsum(true_dag_losses) / np.arange(1, T + 1)

    per_round = pd.DataFrame(data)

    summary_rows = [
        {
            "curve": algorithm_name,
            "total_nll": float(cumulative_algorithm[-1]),
            "mean_nll": float(np.mean(algorithm_losses)),
            "mean_nll_per_node": float(np.mean(algorithm_losses / scored_nodes)),
        },
        {
            "curve": "best_fixed_sampled_pool",
            "total_nll": float(cumulative_best_fixed[-1]),
            "mean_nll": float(np.mean(best_fixed_losses)),
            "mean_nll_per_node": float(np.mean(best_fixed_losses / scored_nodes)),
        },
        {
            "curve": "uniform_mec_expected_mc",
            "total_nll": float(cumulative_uniform[-1]),
            "mean_nll": float(np.mean(uniform_expected_losses)),
            "mean_nll_per_node": float(np.mean(uniform_expected_losses / scored_nodes)),
        },
    ]

    if true_dag_losses is not None:
        summary_rows.append(
            {
                "curve": "true_dag_oracle",
                "total_nll": float(np.sum(true_dag_losses)),
                "mean_nll": float(np.mean(true_dag_losses)),
                "mean_nll_per_node": float(np.mean(true_dag_losses / scored_nodes)),
            }
        )

    summary = pd.DataFrame(summary_rows).sort_values("total_nll").reset_index(drop=True)

    metadata = {
        "algorithm_name": algorithm_name,
        "num_uniform_dags_for_expected_loss": num_uniform_dags_for_expected_loss,
        "num_candidate_dags_for_hindsight": num_candidate_dags_for_hindsight,
        "num_unique_candidate_dags": len(candidate_dags),
        "best_fixed_pool_dag": best_fixed_dag,
        "best_fixed_pool_total_nll": float(candidate_total_losses[best_idx]),
        "true_dag": true_dag,
        "best_fixed_pool_is_true_dag": best_fixed_dag == true_dag if true_dag is not None else None,
        "final_cumulative_regret_to_best_fixed_pool": float(cumulative_regret[-1]),
        "final_average_regret_to_best_fixed_pool": float(cumulative_regret[-1] / T),
        "comparator_note": (
            "Best fixed DAG is minimized over a sampled candidate pool, not over the full MEC."
        ),
    }

    return OnlineLearningMetricsMC(
        per_round=per_round,
        summary=summary,
        metadata=metadata,
    )


@dataclass
class PredictiveEvaluationMC:
    per_round: pd.DataFrame
    summary: pd.DataFrame
    metadata: Dict[str, Any]


def choose_sampled_map_dag(
    posterior_dag_samples: Sequence[DAG],
    local_log_weights,
    n: int,
    default_log_score: Optional[float] = None,
) -> DAG:
    """
    Approximate MAP from sampled posterior DAGs.

    This is not guaranteed to find the true posterior MAP in a huge MEC, but it
    gives a useful high-probability representative DAG.
    """
    unique_dags = sorted(set(canonical_dag(d) for d in posterior_dag_samples))

    log_ws = np.array(
        [
            log_weight_of_dag(
                dag_edges=d,
                local_log_weights=local_log_weights,
                n=n,
                default_log_score=default_log_score,
            )
            for d in unique_dags
        ],
        dtype=float,
    )

    idx = int(np.argmax(log_ws))
    return unique_dags[idx]


def evaluate_posterior_predictive_nll_from_samples(
    problem,
    posterior_dag_samples: Sequence[Sequence[Edge]],
    scorer: LossScorer,
    start_round: int,
    end_round: Optional[int] = None,
    uniform_dag_samples: Optional[Sequence[Sequence[Edge]]] = None,
    map_dag: Optional[Sequence[Edge]] = None,
    show_progress: bool = True,
) -> PredictiveEvaluationMC:
    """
    Held-out posterior-predictive evaluation from sampled DAGs.

    posterior_dag_samples should be sampled with multiplicity from the learned
    posterior. Multiplicity is important: do not deduplicate these samples.

    Computes MC estimates of:
        - posterior expected-DAG NLL;
        - posterior mixture NLL;
        - MAP/sampled-MAP DAG NLL, if map_dag is provided;
        - uniform MEC expected and mixture NLL, if uniform_dag_samples is provided;
        - true DAG oracle NLL, if available.
    """
    posterior_dag_samples = [canonical_dag(d) for d in posterior_dag_samples]

    if len(posterior_dag_samples) == 0:
        raise ValueError("posterior_dag_samples is empty.")

    if uniform_dag_samples is not None:
        uniform_dag_samples = [canonical_dag(d) for d in uniform_dag_samples]

    if map_dag is not None:
        map_dag = canonical_dag(map_dag)

    true_dag = None
    if hasattr(problem, "true_dag_edges") and problem.true_dag_edges is not None:
        true_dag = canonical_dag(problem.true_dag_edges)

    rows = []
    rounds = list(get_round_range(problem, start_round, end_round))

    round_iterator = rounds

    if show_progress:
        round_iterator = tqdm(
            rounds,
            desc="Evaluating held-out predictive NLL",
        )

    for t in round_iterator:
        x_t = problem.intervention_samples[t]
        I_t = problem.intervention_targets[t]
        m_t = num_scored_nodes(problem, t)

        posterior_nlls = np.array(
            [scorer(d, x_t, I_t) for d in posterior_dag_samples],
            dtype=float,
        )

        posterior_expected_dag_nll = float(np.mean(posterior_nlls))
        posterior_expected_dag_nll_se = estimate_mc_se(posterior_nlls)

        posterior_mixture_nll = -logmeanexp(-posterior_nlls)

        row = {
            "round": t,
            "intervention_target": tuple(I_t),
            "num_scored_nodes": m_t,
            "posterior_expected_dag_nll_mc": posterior_expected_dag_nll,
            "posterior_expected_dag_nll_mc_se": posterior_expected_dag_nll_se,
            "posterior_mixture_nll_mc": posterior_mixture_nll,
            "posterior_expected_dag_nll_per_node_mc": posterior_expected_dag_nll / m_t,
            "posterior_mixture_nll_per_node_mc": posterior_mixture_nll / m_t,
        }

        if map_dag is not None:
            map_nll = scorer(map_dag, x_t, I_t)
            row["sampled_map_nll"] = map_nll
            row["sampled_map_nll_per_node"] = map_nll / m_t

        if uniform_dag_samples is not None:
            uniform_nlls = np.array(
                [scorer(d, x_t, I_t) for d in uniform_dag_samples],
                dtype=float,
            )

            uniform_expected_nll = float(np.mean(uniform_nlls))
            uniform_mixture_nll = -logmeanexp(-uniform_nlls)

            row["uniform_mec_expected_nll_mc"] = uniform_expected_nll
            row["uniform_mec_mixture_nll_mc"] = uniform_mixture_nll
            row["uniform_mec_expected_nll_per_node_mc"] = uniform_expected_nll / m_t
            row["uniform_mec_mixture_nll_per_node_mc"] = uniform_mixture_nll / m_t

        if true_dag is not None:
            true_nll = scorer(true_dag, x_t, I_t)
            row["true_dag_nll"] = true_nll
            row["true_dag_nll_per_node"] = true_nll / m_t

        rows.append(row)

    per_round = pd.DataFrame(rows)

    summary_rows = [
        {
            "predictor": "posterior_mixture_mc",
            "mean_nll": float(per_round["posterior_mixture_nll_mc"].mean()),
            "mean_nll_per_node": float(per_round["posterior_mixture_nll_per_node_mc"].mean()),
        },
        {
            "predictor": "posterior_expected_dag_mc",
            "mean_nll": float(per_round["posterior_expected_dag_nll_mc"].mean()),
            "mean_nll_per_node": float(per_round["posterior_expected_dag_nll_per_node_mc"].mean()),
        },
    ]

    if "sampled_map_nll" in per_round.columns:
        summary_rows.append(
            {
                "predictor": "sampled_map_dag",
                "mean_nll": float(per_round["sampled_map_nll"].mean()),
                "mean_nll_per_node": float(per_round["sampled_map_nll_per_node"].mean()),
            }
        )

    if "uniform_mec_mixture_nll_mc" in per_round.columns:
        summary_rows.append(
            {
                "predictor": "uniform_mec_mixture_mc",
                "mean_nll": float(per_round["uniform_mec_mixture_nll_mc"].mean()),
                "mean_nll_per_node": float(per_round["uniform_mec_mixture_nll_per_node_mc"].mean()),
            }
        )

    if "uniform_mec_expected_nll_mc" in per_round.columns:
        summary_rows.append(
            {
                "predictor": "uniform_mec_expected_mc",
                "mean_nll": float(per_round["uniform_mec_expected_nll_mc"].mean()),
                "mean_nll_per_node": float(per_round["uniform_mec_expected_nll_per_node_mc"].mean()),
            }
        )

    if "true_dag_nll" in per_round.columns:
        summary_rows.append(
            {
                "predictor": "true_dag_oracle",
                "mean_nll": float(per_round["true_dag_nll"].mean()),
                "mean_nll_per_node": float(per_round["true_dag_nll_per_node"].mean()),
            }
        )

    summary = (
        pd.DataFrame(summary_rows)
        .sort_values("mean_nll_per_node")
        .reset_index(drop=True)
    )

    metadata = {
        "num_posterior_dag_samples": len(posterior_dag_samples),
        "num_unique_posterior_dag_samples": len(set(posterior_dag_samples)),
        "num_uniform_dag_samples": len(uniform_dag_samples) if uniform_dag_samples is not None else None,
        "num_unique_uniform_dag_samples": len(set(uniform_dag_samples)) if uniform_dag_samples is not None else None,
        "map_dag": map_dag,
        "true_dag": true_dag,
        "map_is_true_dag": map_dag == true_dag if map_dag is not None and true_dag is not None else None,
        "start_round": start_round,
        "end_round": rounds[-1] + 1,
        "num_eval_samples": len(rounds),
        "mc_note": (
            "Posterior mixture and expected-DAG NLL are Monte Carlo estimates "
            "using sampled DAGs with multiplicity."
        ),
    }

    return PredictiveEvaluationMC(
        per_round=per_round,
        summary=summary,
        metadata=metadata,
    )


def evaluate_weighted_posterior_predictive_nll_mc(
    problem,
    local_log_weights,
    max_indegree: int,
    scorer: LossScorer,
    start_round: int,
    end_round: Optional[int] = None,
    num_posterior_dag_samples: int = 5000,
    num_uniform_dag_samples: int = 5000,
    default_log_score: Optional[float] = None,
    show_progress: bool = True,
) -> PredictiveEvaluationMC:
    """
    Convenience wrapper for the current WeightedMecSampler posterior.
    """
    posterior_dags = sample_weighted_posterior_dags(
        problem=problem,
        local_log_weights=local_log_weights,
        max_indegree=max_indegree,
        num_dag_samples=num_posterior_dag_samples,
        default_log_score=default_log_score,
        deduplicate=False,
        show_progress=show_progress,
        desc="Sampling DAGs from learned posterior",
    )
    uniform_dags = sample_uniform_mec_dags(
        cpdag_edges=problem.cpdag_edges,
        num_dag_samples=num_uniform_dag_samples,
        deduplicate=False,
        show_progress=show_progress,
        desc="Sampling DAGs from uniform MEC baseline",
    )
    sampled_map_dag = choose_sampled_map_dag(
        posterior_dag_samples=posterior_dags,
        local_log_weights=local_log_weights,
        n=problem.n,
        default_log_score=default_log_score,
    )

    return evaluate_posterior_predictive_nll_from_samples(
        problem=problem,
        posterior_dag_samples=posterior_dags,
        scorer=scorer,
        start_round=start_round,
        end_round=end_round,
        uniform_dag_samples=uniform_dags,
        map_dag=sampled_map_dag,
        show_progress=show_progress,
    )

def plot_online_learning_curves_mc(metrics: OnlineLearningMetricsMC):
    df = metrics.per_round

    plt.figure(figsize=(9, 5))
    plt.plot(df["round"], df["algorithm_cumulative_nll"], label=metrics.metadata["algorithm_name"])
    plt.plot(df["round"], df["best_fixed_pool_cumulative_nll"], label="best fixed in sampled pool")
    plt.plot(df["round"], df["uniform_mec_expected_cumulative_nll_mc"], label="uniform MEC expected, MC")

    if "true_dag_cumulative_nll" in df.columns:
        plt.plot(df["round"], df["true_dag_cumulative_nll"], label="true DAG oracle")

    plt.xlabel("online round")
    plt.ylabel("cumulative interventional NLL")
    plt.title("Online learning: cumulative interventional NLL")
    plt.legend()
    plt.tight_layout()
    plt.show()


def plot_online_regret_mc(metrics: OnlineLearningMetricsMC):
    df = metrics.per_round

    plt.figure(figsize=(9, 5))
    plt.plot(
        df["round"],
        df["cumulative_regret_to_best_fixed_pool"],
        label="regret to best fixed in sampled pool",
    )
    plt.axhline(0.0, linestyle="--")
    plt.xlabel("online round")
    plt.ylabel("cumulative regret")
    plt.title("Approximate online regret")
    plt.legend()
    plt.tight_layout()
    plt.show()


def plot_online_running_average_per_node_mc(metrics: OnlineLearningMetricsMC):
    df = metrics.per_round

    plt.figure(figsize=(9, 5))
    plt.plot(
        df["round"],
        df["algorithm_nll_per_node"].expanding().mean(),
        label=metrics.metadata["algorithm_name"],
    )
    plt.plot(
        df["round"],
        df["best_fixed_pool_nll_per_node"].expanding().mean(),
        label="best fixed in sampled pool",
    )
    plt.plot(
        df["round"],
        df["uniform_mec_expected_nll_per_node_mc"].expanding().mean(),
        label="uniform MEC expected, MC",
    )

    if "true_dag_nll_per_node" in df.columns:
        plt.plot(
            df["round"],
            df["true_dag_nll_per_node"].expanding().mean(),
            label="true DAG oracle",
        )

    plt.xlabel("online round")
    plt.ylabel("running average NLL per scored variable")
    plt.title("Online learning: normalized running average")
    plt.legend()
    plt.tight_layout()
    plt.show()


def plot_predictive_summary_mc(eval_result: PredictiveEvaluationMC):
    df = eval_result.summary.sort_values("mean_nll_per_node", ascending=True)

    plt.figure(figsize=(8, 4.5))
    plt.barh(df["predictor"], df["mean_nll_per_node"])
    plt.xlabel("held-out NLL per scored variable")
    plt.ylabel("predictor")
    plt.title("Held-out interventional predictive performance")
    plt.tight_layout()
    plt.show()


def plot_predictive_nll_over_time_mc(eval_result: PredictiveEvaluationMC):
    df = eval_result.per_round

    plt.figure(figsize=(9, 5))

    plt.plot(
        df["round"],
        df["posterior_mixture_nll_per_node_mc"],
        label="posterior mixture, MC",
    )
    plt.plot(
        df["round"],
        df["posterior_expected_dag_nll_per_node_mc"],
        label="posterior expected DAG, MC",
    )

    if "sampled_map_nll_per_node" in df.columns:
        plt.plot(
            df["round"],
            df["sampled_map_nll_per_node"],
            label="sampled MAP DAG",
        )

    if "uniform_mec_mixture_nll_per_node_mc" in df.columns:
        plt.plot(
            df["round"],
            df["uniform_mec_mixture_nll_per_node_mc"],
            label="uniform MEC mixture, MC",
        )

    if "true_dag_nll_per_node" in df.columns:
        plt.plot(
            df["round"],
            df["true_dag_nll_per_node"],
            label="true DAG oracle",
        )

    plt.xlabel("held-out round")
    plt.ylabel("NLL per scored variable")
    plt.title("Held-out interventional NLL")
    plt.legend()
    plt.tight_layout()
    plt.show()


def summarize_predictive_by_intervention_target_mc(eval_result: PredictiveEvaluationMC) -> pd.DataFrame:
    df = eval_result.per_round.copy()
    df["target_label"] = df["intervention_target"].astype(str)

    cols = [
        c for c in df.columns
        if c.endswith("_per_node") or c.endswith("_per_node_mc")
    ]

    return (
        df.groupby("target_label")[cols]
        .mean()
        .reset_index()
        .sort_values("target_label")
    )

