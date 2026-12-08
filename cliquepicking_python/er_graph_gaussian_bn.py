from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import math
import numpy as np
import pandas as pd
import cliquepicking as cp

try:
    from tqdm import tqdm
except Exception:
    def tqdm(iterable=None, *args, **kwargs):
        return iterable

from synthetic_binary_bn import (
    Edge,
    ParentSet,
    cpdag_from_undirected_edges,
    possible_parent_sets_from_cpdag,
    parents_from_dag_edges,
)

from er_graph_binary_bn import (
    er_chordal_random_dag,
    complete_random_order_dag,
    skeleton_edges_from_dag_edges,
    max_skeleton_degree,
)


# ---------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------


@dataclass
class GaussianLocalModel:
    v: int
    parents: ParentSet
    intercept: float
    beta: np.ndarray
    sigma2: float


@dataclass
class GaussianOnlineProblem:
    n: int
    cpdag_edges: List[Edge]
    true_dag_edges: List[Edge]

    observational_data: np.ndarray

    intervention_targets: List[ParentSet]
    intervention_values: List[Dict[int, float]]
    intervention_samples: np.ndarray

    candidate_parent_sets: Dict[int, List[ParentSet]]
    local_gaussian_models: Dict[Tuple[int, ParentSet], GaussianLocalModel]

    structural_coefficients: Dict[Edge, float]
    noise_std: np.ndarray


@dataclass
class GaussianOnlineRunResult:
    sampled_losses: np.ndarray
    cumulative_sampled_losses: np.ndarray
    sampled_dags: List[List[Edge]]
    log_partitions: np.ndarray
    final_local_log_weights: Dict[Tuple[int, ParentSet], float]


# ---------------------------------------------------------------------
# Basic graph helpers
# ---------------------------------------------------------------------


def _canonical_parent_set(parents: Sequence[int]) -> ParentSet:
    return tuple(sorted(int(p) for p in parents))


def _topological_order(n: int, dag_edges: Sequence[Edge]) -> List[int]:
    children: Dict[int, List[int]] = {i: [] for i in range(n)}
    indegree = [0 for _ in range(n)]

    for u, v in dag_edges:
        u = int(u)
        v = int(v)
        children[u].append(v)
        indegree[v] += 1

    queue = [i for i in range(n) if indegree[i] == 0]
    order: List[int] = []

    while queue:
        v = queue.pop(0)
        order.append(v)

        for w in children[v]:
            indegree[w] -= 1
            if indegree[w] == 0:
                queue.append(w)

    if len(order) != n:
        raise ValueError("The supplied directed graph is not acyclic.")

    return order


def _make_undirected_cpdag_from_skeleton(
    n: int,
    skeleton_edges: Sequence[Tuple[int, int]],
) -> List[Edge]:
    """
    Compatibility wrapper around cpdag_from_undirected_edges.

    Some earlier versions used cpdag_from_undirected_edges(n, edges);
    others used cpdag_from_undirected_edges(edges).
    """
    try:
        return list(cpdag_from_undirected_edges(n, skeleton_edges))
    except TypeError:
        return list(cpdag_from_undirected_edges(skeleton_edges))


def _max_dag_indegree(n: int, dag_edges: Sequence[Edge]) -> int:
    parents = parents_from_dag_edges(n, dag_edges)
    return max(len(ps) for ps in parents)


def _greedy_coloring_intervention_targets(
    n: int,
    skeleton_edges: Sequence[Tuple[int, int]],
) -> List[ParentSet]:
    """
    Simple greedy coloring of the skeleton. Each color class gives a
    simultaneous intervention target consisting of pairwise non-adjacent nodes.
    """
    adj = {i: set() for i in range(n)}

    for a, b in skeleton_edges:
        a = int(a)
        b = int(b)
        adj[a].add(b)
        adj[b].add(a)

    order = sorted(range(n), key=lambda v: len(adj[v]), reverse=True)

    color: Dict[int, int] = {}

    for v in order:
        used = {color[u] for u in adj[v] if u in color}
        c = 0
        while c in used:
            c += 1
        color[v] = c

    targets_by_color: Dict[int, List[int]] = {}

    for v, c in color.items():
        targets_by_color.setdefault(c, []).append(v)

    return [
        tuple(sorted(vertices))
        for _, vertices in sorted(targets_by_color.items())
        if len(vertices) > 0
    ]


def make_gaussian_intervention_target_pool(
    n: int,
    skeleton_edges: Sequence[Tuple[int, int]],
    target_style: str = "coloring",
) -> List[ParentSet]:
    """
    Construct the pool of possible intervention targets.

    target_style:
        "atomic" or "single_node":
            singleton interventions (0,), (1,), ...

        "coloring":
            simultaneous interventions on greedy color classes of the skeleton.
    """
    target_style = str(target_style).lower()

    if target_style in {"atomic", "single_node", "single-node"}:
        return [(i,) for i in range(n)]

    if target_style == "coloring":
        return _greedy_coloring_intervention_targets(n, skeleton_edges)

    raise ValueError(
        f"Unknown target_style={target_style!r}. "
        "Use 'atomic', 'single_node', or 'coloring'."
    )


# ---------------------------------------------------------------------
# Linear Gaussian SCM generation
# ---------------------------------------------------------------------


def sample_linear_gaussian_parameters(
    n: int,
    dag_edges: Sequence[Edge],
    rng: np.random.Generator,
    coef_low: float = 0.5,
    coef_high: float = 1.5,
    noise_std_low: float = 0.8,
    noise_std_high: float = 1.2,
    scale_by_indegree: bool = True,
) -> Tuple[Dict[Edge, float], np.ndarray]:
    """
    Sample coefficients and structural noise levels for a linear Gaussian SCM:

        X_v = sum_{u in Pa(v)} B_{u,v} X_u + eps_v,
        eps_v ~ N(0, sigma_v^2).
    """
    parents = parents_from_dag_edges(n, dag_edges)

    structural_coefficients: Dict[Edge, float] = {}

    for u, v in dag_edges:
        u = int(u)
        v = int(v)

        magnitude = float(rng.uniform(coef_low, coef_high))
        sign = float(rng.choice([-1.0, 1.0]))

        if scale_by_indegree:
            denom = math.sqrt(max(1, len(parents[v])))
            magnitude /= denom

        structural_coefficients[(u, v)] = sign * magnitude

    noise_std = rng.uniform(noise_std_low, noise_std_high, size=n).astype(float)

    return structural_coefficients, noise_std


def sample_from_linear_gaussian_scm(
    n: int,
    dag_edges: Sequence[Edge],
    structural_coefficients: Dict[Edge, float],
    noise_std: np.ndarray,
    rng: np.random.Generator,
    intervention_values: Optional[Dict[int, float]] = None,
    intervention_noise_std: float = 0.0,
) -> np.ndarray:
    """
    Sample one vector from the linear Gaussian SCM.

    intervention_values:
        Dictionary {v: value}. If v is present, X_v is set exogenously
        to that value, optionally with small intervention noise.
    """
    if intervention_values is None:
        intervention_values = {}

    intervention_values = {
        int(v): float(value)
        for v, value in intervention_values.items()
    }

    parents = parents_from_dag_edges(n, dag_edges)
    order = _topological_order(n, dag_edges)

    x = np.zeros(n, dtype=float)

    for v in order:
        if v in intervention_values:
            value = intervention_values[v]

            if intervention_noise_std > 0:
                value += float(rng.normal(0.0, intervention_noise_std))

            x[v] = value
            continue

        mean = 0.0

        for u in parents[v]:
            mean += structural_coefficients[(int(u), int(v))] * x[int(u)]

        x[v] = mean + float(rng.normal(0.0, noise_std[v]))

    return x


def sample_gaussian_dataset(
    num_samples: int,
    n: int,
    dag_edges: Sequence[Edge],
    structural_coefficients: Dict[Edge, float],
    noise_std: np.ndarray,
    rng: np.random.Generator,
    intervention_values: Optional[Dict[int, float]] = None,
    intervention_noise_std: float = 0.0,
) -> np.ndarray:
    """
    Sample an i.i.d. dataset from one observational or interventional SCM.
    """
    data = np.zeros((num_samples, n), dtype=float)

    for i in range(num_samples):
        data[i] = sample_from_linear_gaussian_scm(
            n=n,
            dag_edges=dag_edges,
            structural_coefficients=structural_coefficients,
            noise_std=noise_std,
            rng=rng,
            intervention_values=intervention_values,
            intervention_noise_std=intervention_noise_std,
        )

    return data


def generate_gaussian_intervention_stream_from_target_pool(
    target_pool: Sequence[ParentSet],
    T: int,
    rng: np.random.Generator,
    value_mode: str = "normal",
    intervention_shift: float = 2.0,
    intervention_std: float = 1.0,
) -> Tuple[List[ParentSet], List[Dict[int, float]]]:
    """
    Generate a stream of hard-intervention targets and values.

    value_mode:
        "normal":
            X_v := Normal(0, intervention_std^2)

        "random_shift":
            X_v := +intervention_shift or -intervention_shift with prob 1/2

        "positive_shift":
            X_v := +intervention_shift

        "zero":
            X_v := 0
    """
    if len(target_pool) == 0:
        raise ValueError("target_pool must be non-empty.")

    value_mode = str(value_mode).lower()

    intervention_targets: List[ParentSet] = []
    intervention_values: List[Dict[int, float]] = []

    for _ in range(T):
        target = tuple(int(v) for v in target_pool[int(rng.integers(len(target_pool)))])
        values: Dict[int, float] = {}

        for v in target:
            if value_mode == "normal":
                values[v] = float(rng.normal(0.0, intervention_std))

            elif value_mode == "random_shift":
                sign = float(rng.choice([-1.0, 1.0]))
                values[v] = sign * float(intervention_shift)

            elif value_mode == "positive_shift":
                values[v] = float(intervention_shift)

            elif value_mode == "zero":
                values[v] = 0.0

            else:
                raise ValueError(
                    f"Unknown intervention value_mode={value_mode!r}. "
                    "Use 'normal', 'random_shift', 'positive_shift', or 'zero'."
                )

        intervention_targets.append(tuple(sorted(target)))
        intervention_values.append(values)

    return intervention_targets, intervention_values


# ---------------------------------------------------------------------
# Gaussian local regressions
# ---------------------------------------------------------------------


def fit_gaussian_regression(
    data: np.ndarray,
    v: int,
    parents: Sequence[int],
    ridge_lambda: float = 1e-6,
    min_sigma2: float = 1e-6,
) -> GaussianLocalModel:
    """
    Fit the Gaussian local model:

        X_v = intercept + beta^T X_parents + eps,
        eps ~ N(0, sigma^2).

    Parameters are fitted from the supplied data. The intercept is unpenalized;
    ridge regularization is applied only to parent coefficients.
    """
    v = int(v)
    parents = _canonical_parent_set(parents)

    y = np.asarray(data[:, v], dtype=float)

    if len(parents) == 0:
        intercept = float(np.mean(y))
        beta = np.zeros(0, dtype=float)
        residual = y - intercept
        sigma2 = float(np.mean(residual ** 2))
        sigma2 = max(sigma2, float(min_sigma2))

        return GaussianLocalModel(
            v=v,
            parents=parents,
            intercept=intercept,
            beta=beta,
            sigma2=sigma2,
        )

    X_par = np.asarray(data[:, list(parents)], dtype=float)
    X_design = np.column_stack([np.ones(X_par.shape[0]), X_par])

    penalty = np.eye(X_design.shape[1], dtype=float) * float(ridge_lambda)
    penalty[0, 0] = 0.0

    lhs = X_design.T @ X_design + penalty
    rhs = X_design.T @ y

    coef = np.linalg.solve(lhs, rhs)

    intercept = float(coef[0])
    beta = np.asarray(coef[1:], dtype=float)

    residual = y - X_design @ coef
    sigma2 = float(np.mean(residual ** 2))
    sigma2 = max(sigma2, float(min_sigma2))

    return GaussianLocalModel(
        v=v,
        parents=parents,
        intercept=intercept,
        beta=beta,
        sigma2=sigma2,
    )


def estimate_gaussian_conditionals(
    data: np.ndarray,
    candidate_parent_sets: Dict[int, List[ParentSet]],
    ridge_lambda: float = 1e-6,
    min_sigma2: float = 1e-6,
) -> Dict[Tuple[int, ParentSet], GaussianLocalModel]:
    """
    Fit Gaussian local regressions for every candidate parent set.
    """
    local_models: Dict[Tuple[int, ParentSet], GaussianLocalModel] = {}

    for v, parent_sets in candidate_parent_sets.items():
        v = int(v)

        for ps in parent_sets:
            ps = _canonical_parent_set(ps)

            local_models[(v, ps)] = fit_gaussian_regression(
                data=data,
                v=v,
                parents=ps,
                ridge_lambda=ridge_lambda,
                min_sigma2=min_sigma2,
            )

    return local_models


def gaussian_conditional_log_prob(
    x: np.ndarray,
    model: GaussianLocalModel,
) -> float:
    """
    Compute log p(x_v | x_parents) under a fitted Gaussian local model.
    """
    v = int(model.v)
    parents = tuple(model.parents)

    mean = float(model.intercept)

    if len(parents) > 0:
        x_par = np.asarray(x[list(parents)], dtype=float)
        mean += float(np.dot(model.beta, x_par))

    resid = float(x[v] - mean)
    sigma2 = float(model.sigma2)

    return -0.5 * (
        math.log(2.0 * math.pi * sigma2)
        + (resid * resid) / sigma2
    )


def get_or_fit_gaussian_local_model(
    problem: GaussianOnlineProblem,
    v: int,
    parents: Sequence[int],
    ridge_lambda: float = 1e-6,
    min_sigma2: float = 1e-6,
) -> GaussianLocalModel:
    """
    Return the local model for (v, parents). If it is missing, fit it lazily
    from observational data.

    This is deliberately conservative: it mutates problem.local_gaussian_models
    but does NOT add the parent set to problem.candidate_parent_sets. The latter
    table controls which parent sets the RWM sampler can use, and we should not
    expand that class merely because an external oracle/baseline DAG was scored.
    """
    v = int(v)
    ps = _canonical_parent_set(parents)
    key = (v, ps)

    if key not in problem.local_gaussian_models:
        problem.local_gaussian_models[key] = fit_gaussian_regression(
            data=problem.observational_data,
            v=v,
            parents=ps,
            ridge_lambda=ridge_lambda,
            min_sigma2=min_sigma2,
        )

    return problem.local_gaussian_models[key]


# ---------------------------------------------------------------------
# NLL scorers
# ---------------------------------------------------------------------


def interventional_log_loss_for_dag_gaussian(
    dag_edges: Sequence[Edge],
    x: np.ndarray,
    intervention_target: Sequence[int],
    local_gaussian_models: Dict[Tuple[int, ParentSet], GaussianLocalModel],
    n: int,
) -> float:
    """
    Negative log-likelihood for one interventional sample under a DAG, using
    an already-fitted local model table.

    This version does not fit missing models; it is useful for fixed baselines
    that supply their own local model table.
    """
    parents = parents_from_dag_edges(n, dag_edges)
    target = set(int(v) for v in intervention_target)

    loss = 0.0

    for v in range(n):
        if v in target:
            continue

        ps = _canonical_parent_set(parents[v])
        key = (v, ps)

        if key not in local_gaussian_models:
            raise KeyError(
                f"No Gaussian local model for node {v} with parents {ps}."
            )

        loss -= gaussian_conditional_log_prob(
            x=x,
            model=local_gaussian_models[key],
        )

    return float(loss)


def interventional_log_loss_for_dag_gaussian_problem(
    problem: GaussianOnlineProblem,
    dag_edges: Sequence[Edge],
    x: np.ndarray,
    intervention_target: Sequence[int],
    ridge_lambda: float = 1e-6,
    min_sigma2: float = 1e-6,
) -> float:
    """
    Negative log-likelihood for one interventional sample under a DAG.

    This version lazily fits any missing local Gaussian model from observational
    data. This is the safer version for estimated CPDAG experiments.
    """
    parents = parents_from_dag_edges(problem.n, dag_edges)
    target = set(int(v) for v in intervention_target)

    loss = 0.0

    for v in range(problem.n):
        if v in target:
            continue

        model = get_or_fit_gaussian_local_model(
            problem=problem,
            v=v,
            parents=parents[v],
            ridge_lambda=ridge_lambda,
            min_sigma2=min_sigma2,
        )

        loss -= gaussian_conditional_log_prob(
            x=x,
            model=model,
        )

    return float(loss)


def make_gaussian_interventional_nll_scorer(
    problem: GaussianOnlineProblem,
    ridge_lambda: float = 1e-6,
    min_sigma2: float = 1e-6,
) -> Callable[[Sequence[Edge], np.ndarray, Sequence[int]], float]:
    """
    Return a scorer with signature:

        scorer(dag_edges, x, intervention_target) -> NLL

    Compatible with the MC evaluation code.
    """
    def scorer(
        dag_edges: Sequence[Edge],
        x: np.ndarray,
        intervention_target: Sequence[int],
    ) -> float:
        return interventional_log_loss_for_dag_gaussian_problem(
            problem=problem,
            dag_edges=dag_edges,
            x=x,
            intervention_target=intervention_target,
            ridge_lambda=ridge_lambda,
            min_sigma2=min_sigma2,
        )

    return scorer


# ---------------------------------------------------------------------
# RWM local weights
# ---------------------------------------------------------------------


def initial_local_log_weights_gaussian(
    problem: Optional[GaussianOnlineProblem] = None,
    candidate_parent_sets: Optional[Dict[int, List[ParentSet]]] = None,
) -> Dict[Tuple[int, ParentSet], float]:
    """
    Initial log-weights over candidate local parent sets.

    All candidate local scores are initialized to 0, i.e. local weight 1.
    """
    if candidate_parent_sets is None:
        if problem is None:
            raise ValueError("Provide either problem or candidate_parent_sets.")
        candidate_parent_sets = problem.candidate_parent_sets

    local_log_weights: Dict[Tuple[int, ParentSet], float] = {}

    for v, parent_sets in candidate_parent_sets.items():
        v = int(v)

        for ps in parent_sets:
            ps = _canonical_parent_set(ps)
            local_log_weights[(v, ps)] = 0.0

    return local_log_weights


def local_log_weights_to_entries(
    local_log_weights: Dict[Tuple[int, ParentSet], float],
) -> List[Tuple[int, List[int], float]]:
    """
    Convert {(v, parents): log_weight} to the Python wrapper format expected
    by cp.WeightedMecSampler.
    """
    entries: List[Tuple[int, List[int], float]] = []

    for (v, ps), log_w in local_log_weights.items():
        entries.append((int(v), list(ps), float(log_w)))

    return entries


def update_local_log_weights_gaussian_in_place(
    local_log_weights: Dict[Tuple[int, ParentSet], float],
    x: np.ndarray,
    intervention_target: Sequence[int],
    problem_or_local_models: Optional[Any] = None,
    eta: float = 1.0,
    ridge_lambda: float = 1e-6,
    min_sigma2: float = 1e-6,
    *,
    problem: Optional[GaussianOnlineProblem] = None,
    local_gaussian_models: Optional[Dict[Tuple[int, ParentSet], GaussianLocalModel]] = None,
) -> None:
    """
    In-place RWM update:

        log w_{v,P} <- log w_{v,P} + eta * log p_hat(x_v | x_P)

    for v not intervened on.

    Supports both usages:

        update_local_log_weights_gaussian_in_place(
            local_weights, x, I, problem=problem
        )

    and older-style usage:

        update_local_log_weights_gaussian_in_place(
            local_weights, x, I, local_gaussian_models
        )
    """
    if problem is None and isinstance(problem_or_local_models, GaussianOnlineProblem):
        problem = problem_or_local_models

    if (
        local_gaussian_models is None
        and isinstance(problem_or_local_models, dict)
    ):
        local_gaussian_models = problem_or_local_models

    target = set(int(v) for v in intervention_target)

    for key in list(local_log_weights.keys()):
        v, ps = key
        v = int(v)
        ps = _canonical_parent_set(ps)

        if v in target:
            continue

        if problem is not None:
            model = get_or_fit_gaussian_local_model(
                problem=problem,
                v=v,
                parents=ps,
                ridge_lambda=ridge_lambda,
                min_sigma2=min_sigma2,
            )

        elif local_gaussian_models is not None:
            model_key = (v, ps)

            if model_key not in local_gaussian_models:
                raise KeyError(
                    f"No Gaussian local model for node {v} with parents {ps}."
                )

            model = local_gaussian_models[model_key]

        else:
            raise ValueError(
                "Provide either problem or local_gaussian_models."
            )

        local_log_weights[key] += float(eta) * gaussian_conditional_log_prob(
            x=x,
            model=model,
        )


# ---------------------------------------------------------------------
# Online RWM runner
# ---------------------------------------------------------------------


def run_online_weighted_sampler_gaussian(
    problem: GaussianOnlineProblem,
    max_indegree: int,
    eta: float = 1.0,
    num_rounds: Optional[int] = None,
    default_log_score: Optional[float] = None,
    show_progress: bool = True,
) -> GaussianOnlineRunResult:
    """
    Run online randomized weighted majority over DAG extensions of problem.cpdag_edges.
    """
    if num_rounds is None:
        num_rounds = len(problem.intervention_targets)

    num_rounds = int(num_rounds)

    if num_rounds > len(problem.intervention_targets):
        raise ValueError(
            "num_rounds exceeds the available intervention stream length."
        )

    local_log_weights = initial_local_log_weights_gaussian(problem=problem)

    sampled_losses = np.zeros(num_rounds, dtype=float)
    cumulative_sampled_losses = np.zeros(num_rounds, dtype=float)
    log_partitions = np.zeros(num_rounds, dtype=float)
    sampled_dags: List[List[Edge]] = []

    iterator = range(num_rounds)

    if show_progress:
        iterator = tqdm(iterator, desc="Gaussian RWM rounds")

    cumulative = 0.0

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

    return GaussianOnlineRunResult(
        sampled_losses=sampled_losses,
        cumulative_sampled_losses=cumulative_sampled_losses,
        sampled_dags=sampled_dags,
        log_partitions=log_partitions,
        final_local_log_weights=dict(local_log_weights),
    )


# ---------------------------------------------------------------------
# Main problem generator
# ---------------------------------------------------------------------


def make_er_graph_gaussian_problem(
    n: int = 20,
    edge_prob: float = 0.10,
    num_observational_samples: int = 20_000,
    num_interventional_samples: int = 2_000,
    seed: int = 1,
    graph_family: str = "er_chordal",
    target_style: str = "coloring",
    intervention_value_mode: str = "normal",
    intervention_shift: float = 2.0,
    intervention_std: float = 1.0,
    intervention_noise_std: float = 0.0,
    coef_low: float = 0.5,
    coef_high: float = 1.5,
    noise_std_low: float = 0.8,
    noise_std_high: float = 1.2,
    ridge_lambda: float = 1e-6,
    min_sigma2: float = 1e-6,
    candidate_max_indegree: Optional[int] = None,
    scale_coefficients_by_indegree: bool = True,
) -> GaussianOnlineProblem:
    """
    Create a synthetic Gaussian online causal-discovery problem.

    The returned problem has:
        - a true linear Gaussian DAG,
        - an observationally identified fully undirected CPDAG skeleton,
        - observational data used to fit local Gaussian conditionals,
        - an online interventional stream.
    """
    seed_seq = np.random.SeedSequence(seed)
    (
        seed_graph,
        seed_params,
        seed_observational,
        seed_intervention_design,
        seed_intervention_samples,
    ) = seed_seq.spawn(5)
    rng_graph = np.random.default_rng(seed_graph)
    rng_params = np.random.default_rng(seed_params)
    rng_observational = np.random.default_rng(seed_observational)
    rng_intervention_design = np.random.default_rng(seed_intervention_design)
    rng_intervention_samples = np.random.default_rng(seed_intervention_samples)

    graph_family = str(graph_family).lower()

    if graph_family == "er_chordal":
        true_dag_edges = list(
            er_chordal_random_dag(
                n=n,
                edge_prob=edge_prob,
                rng=rng_graph,
                relabel=True,
            )
        )

    elif graph_family == "complete":
        true_dag_edges = list(
            complete_random_order_dag(
                n=n,
                rng=rng_graph,
                relabel=True,
            )
        )

    else:
        raise ValueError(
            f"Unknown graph_family={graph_family!r}. "
            "Use 'er_chordal' or 'complete'."
        )

    true_dag_edges = [
        (int(u), int(v))
        for u, v in true_dag_edges
    ]

    skeleton_edges = list(skeleton_edges_from_dag_edges(true_dag_edges))
    skeleton_edges = [
        tuple(sorted((int(a), int(b))))
        for a, b in skeleton_edges
    ]

    cpdag_edges = _make_undirected_cpdag_from_skeleton(
        n=n,
        skeleton_edges=skeleton_edges,
    )

    structural_coefficients, noise_std = sample_linear_gaussian_parameters(
        n=n,
        dag_edges=true_dag_edges,
        rng=rng_params,
        coef_low=coef_low,
        coef_high=coef_high,
        noise_std_low=noise_std_low,
        noise_std_high=noise_std_high,
        scale_by_indegree=scale_coefficients_by_indegree,
    )

    observational_data = sample_gaussian_dataset(
        num_samples=num_observational_samples,
        n=n,
        dag_edges=true_dag_edges,
        structural_coefficients=structural_coefficients,
        noise_std=noise_std,
        rng=rng_observational,
        intervention_values=None,
        intervention_noise_std=0.0,
    )

    if candidate_max_indegree is None:
        candidate_max_indegree = max_skeleton_degree(n, skeleton_edges)
  
    candidate_parent_sets = possible_parent_sets_from_cpdag(
        n=n,
        cpdag_edges=cpdag_edges,
        max_indegree=candidate_max_indegree,
    )

    local_gaussian_models = estimate_gaussian_conditionals(
        data=observational_data,
        candidate_parent_sets=candidate_parent_sets,
        ridge_lambda=ridge_lambda,
        min_sigma2=min_sigma2,
    )

    target_pool = make_gaussian_intervention_target_pool(
        n=n,
        skeleton_edges=skeleton_edges,
        target_style=target_style,
    )

    intervention_targets, intervention_values = (
        generate_gaussian_intervention_stream_from_target_pool(
            target_pool=target_pool,
            T=num_interventional_samples,
            rng=rng_intervention_design,
            value_mode=intervention_value_mode,
            intervention_shift=intervention_shift,
            intervention_std=intervention_std,
        )
    )

    intervention_samples = np.zeros((num_interventional_samples, n), dtype=float)

    for t in range(num_interventional_samples):
        intervention_samples[t] = sample_from_linear_gaussian_scm(
            n=n,
            dag_edges=true_dag_edges,
            structural_coefficients=structural_coefficients,
            noise_std=noise_std,
            rng=rng_intervention_samples,
            intervention_values=intervention_values[t],
            intervention_noise_std=intervention_noise_std,
        )

    return GaussianOnlineProblem(
        n=n,
        cpdag_edges=list(cpdag_edges),
        true_dag_edges=list(true_dag_edges),
        observational_data=observational_data,
        intervention_targets=intervention_targets,
        intervention_values=intervention_values,
        intervention_samples=intervention_samples,
        candidate_parent_sets=candidate_parent_sets,
        local_gaussian_models=local_gaussian_models,
        structural_coefficients=structural_coefficients,
        noise_std=noise_std,
    )