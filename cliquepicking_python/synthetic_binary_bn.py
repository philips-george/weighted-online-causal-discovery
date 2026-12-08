from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations, product
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import math
import numpy as np
import cliquepicking as cp


Edge = Tuple[int, int]
ParentSet = Tuple[int, ...]
Assignment = Tuple[int, ...]
CPT = Dict[Tuple[int, ParentSet, Assignment], float]
LocalLogWeights = Dict[Tuple[int, ParentSet], float]


# ---------------------------------------------------------------------
# Basic graph utilities
# ---------------------------------------------------------------------

def canonical_edges(edges: Iterable[Edge]) -> List[Edge]:
    return sorted((int(u), int(v)) for u, v in edges)


def parents_from_dag_edges(n: int, dag_edges: Sequence[Edge]) -> List[ParentSet]:
    parents = [[] for _ in range(n)]
    for u, v in dag_edges:
        parents[v].append(u)
    return [tuple(sorted(p)) for p in parents]


def children_from_dag_edges(n: int, dag_edges: Sequence[Edge]) -> List[List[int]]:
    children = [[] for _ in range(n)]
    for u, v in dag_edges:
        children[u].append(v)
    return children


def topological_order(n: int, dag_edges: Sequence[Edge]) -> List[int]:
    children = children_from_dag_edges(n, dag_edges)
    indeg = [0] * n
    for _, v in dag_edges:
        indeg[v] += 1

    queue = [v for v in range(n) if indeg[v] == 0]
    order = []

    while queue:
        u = queue.pop(0)
        order.append(u)
        for v in children[u]:
            indeg[v] -= 1
            if indeg[v] == 0:
                queue.append(v)

    if len(order) != n:
        raise ValueError("Input graph is not acyclic.")

    return order


def cpdag_from_undirected_edges(n: int, undirected_edges: Sequence[Tuple[int, int]]) -> List[Edge]:
    cpdag_edges: List[Edge] = []
    for u, v in undirected_edges:
        if u == v:
            raise ValueError("Self-loop in undirected skeleton.")
        cpdag_edges.append((u, v))
        cpdag_edges.append((v, u))
    return canonical_edges(cpdag_edges)


def parse_cpdag(n: int, cpdag_edges: Sequence[Edge]) -> Tuple[List[Tuple[int, int]], List[Edge]]:
    """
    Returns:
        undirected_pairs: list of unordered pairs (u,v), u < v
        directed_edges: directed edges u -> v
    """
    edge_set = set(cpdag_edges)
    undirected_pairs = []
    directed_edges = []

    seen_undirected = set()

    for u, v in edge_set:
        if (v, u) in edge_set:
            a, b = sorted((u, v))
            if (a, b) not in seen_undirected:
                seen_undirected.add((a, b))
                undirected_pairs.append((a, b))
        else:
            directed_edges.append((u, v))

    return sorted(undirected_pairs), sorted(directed_edges)


def possible_parent_sets_from_cpdag(
    n: int,
    cpdag_edges: Sequence[Edge],
    max_indegree: int,
) -> Dict[int, List[ParentSet]]:
    """
    Candidate parent sets for decomposable scoring.

    For a CPDAG, directed parents are mandatory. Undirected neighbors may or may
    not become parents, depending on the DAG extension.
    """
    undirected_pairs, directed_edges = parse_cpdag(n, cpdag_edges)

    directed_parents = [set() for _ in range(n)]
    undirected_neighbors = [set() for _ in range(n)]

    for u, v in directed_edges:
        directed_parents[v].add(u)

    for u, v in undirected_pairs:
        undirected_neighbors[u].add(v)
        undirected_neighbors[v].add(u)

    out: Dict[int, List[ParentSet]] = {}

    for v in range(n):
        fixed = tuple(sorted(directed_parents[v]))
        optional = sorted(undirected_neighbors[v])

        parent_sets = []
        max_optional = max_indegree - len(fixed)

        if max_optional < 0:
            out[v] = []
            continue

        for r in range(max_optional + 1):
            for subset in combinations(optional, r):
                ps = tuple(sorted(fixed + tuple(subset)))
                parent_sets.append(ps)

        out[v] = sorted(set(parent_sets))

    return out


# ---------------------------------------------------------------------
# Chordal / moral skeleton generator
# ---------------------------------------------------------------------

def generate_connected_chordal_skeleton(
    n: int,
    max_clique_size: int,
    rng: np.random.Generator,
) -> List[Tuple[int, int]]:
    """
    Generate a connected chordal graph by adding each new vertex simplicially.

    Construction:
        start with vertex 0;
        for each new vertex v, choose an existing clique C;
        choose a nonempty separator S subset C with |S| <= max_clique_size - 1;
        connect v to every node in S.

    This guarantees chordality and connectedness. If the sampled true DAG is an
    acyclic moral orientation of this skeleton, the corresponding essential graph
    is the fully undirected chordal graph.
    """
    if n <= 0:
        raise ValueError("n must be positive.")
    if max_clique_size < 2:
        raise ValueError("max_clique_size must be at least 2 for connected graphs.")
    if n == 1:
        return []

    edges = set()
    cliques: List[Tuple[int, ...]] = [(0,)]

    for v in range(1, n):
        base_clique = cliques[int(rng.integers(len(cliques)))]
        max_sep_size = min(len(base_clique), max_clique_size - 1)

        sep_size = int(rng.integers(1, max_sep_size + 1))
        sep = tuple(sorted(rng.choice(base_clique, size=sep_size, replace=False).tolist()))

        for u in sep:
            a, b = sorted((u, v))
            edges.add((a, b))

        new_clique = tuple(sorted(sep + (v,)))
        cliques.append(new_clique)

    return sorted(edges)


def sample_true_dag_from_cpdag(cpdag_edges: Sequence[Edge]) -> List[Edge]:
    """
    Uniformly sample a DAG extension using the existing unweighted sampler.
    """
    sampler = cp.MecSampler(list(cpdag_edges))
    return canonical_edges(sampler.sample_dag())


# ---------------------------------------------------------------------
# Binary Bayesian network generation and sampling
# ---------------------------------------------------------------------

def all_binary_assignments(k: int) -> Iterable[Assignment]:
    return product([0, 1], repeat=k)


def sample_random_binary_cpts(
    n: int,
    dag_edges: Sequence[Edge],
    rng: np.random.Generator,
    beta_concentration: float = 1.0,
    min_prob: float = 0.05,
) -> CPT:
    """
    Sample strictly positive binary CPTs.

    For each node v and each parent assignment a, sample

        P(X_v = 1 | X_pa = a)

    from Beta(beta_concentration, beta_concentration), clipped to
    [min_prob, 1 - min_prob].
    """
    if not (0.0 < min_prob < 0.5):
        raise ValueError("min_prob must lie in (0, 0.5).")

    parents = parents_from_dag_edges(n, dag_edges)
    cpt: CPT = {}

    for v in range(n):
        ps = parents[v]
        for assignment in all_binary_assignments(len(ps)):
            p = rng.beta(beta_concentration, beta_concentration)
            p = float(np.clip(p, min_prob, 1.0 - min_prob))
            cpt[(v, ps, tuple(assignment))] = p

    return cpt


def sample_from_binary_bn(
    n: int,
    dag_edges: Sequence[Edge],
    cpt: CPT,
    rng: np.random.Generator,
    intervention_target: Sequence[int] = (),
    intervention_values: Optional[Dict[int, int]] = None,
) -> np.ndarray:
    """
    Sample one observation from the BN under a hard intervention.

    For v in intervention_target, X_v is set to intervention_values[v] if supplied;
    otherwise it is sampled from Bernoulli(1/2). Intervened variables are still
    available as parents of downstream variables.
    """
    target = set(intervention_target)
    intervention_values = intervention_values or {}

    parents = parents_from_dag_edges(n, dag_edges)
    order = topological_order(n, dag_edges)

    x = np.zeros(n, dtype=np.int8)

    for v in order:
        if v in target:
            if v in intervention_values:
                x[v] = int(intervention_values[v])
            else:
                x[v] = int(rng.integers(2))
            continue

        ps = parents[v]
        assignment = tuple(int(x[p]) for p in ps)
        p1 = cpt[(v, ps, assignment)]
        x[v] = int(rng.random() < p1)

    return x


def sample_dataset(
    n: int,
    dag_edges: Sequence[Edge],
    cpt: CPT,
    rng: np.random.Generator,
    num_samples: int,
    intervention_target: Sequence[int] = (),
    intervention_values: Optional[Dict[int, int]] = None,
) -> np.ndarray:
    return np.vstack(
        [
            sample_from_binary_bn(
                n=n,
                dag_edges=dag_edges,
                cpt=cpt,
                rng=rng,
                intervention_target=intervention_target,
                intervention_values=intervention_values,
            )
            for _ in range(num_samples)
        ]
    )


# ---------------------------------------------------------------------
# Observational conditional estimates for arbitrary candidate parent sets
# ---------------------------------------------------------------------

def estimate_candidate_conditionals(
    data: np.ndarray,
    candidate_parent_sets: Dict[int, List[ParentSet]],
    laplace_alpha: float = 1.0,
) -> CPT:
    """
    Estimate P(X_v=1 | X_P=a) for every candidate parent set P using only
    observational data.

    This is the plug-in estimate used by the online weighted algorithm.
    """
    n = data.shape[1]
    out: CPT = {}

    for v in range(n):
        for ps in candidate_parent_sets[v]:
            for assignment in all_binary_assignments(len(ps)):
                mask = np.ones(data.shape[0], dtype=bool)

                for idx, p in enumerate(ps):
                    mask &= data[:, p] == assignment[idx]

                subset = data[mask, v]

                num_ones = int(subset.sum())
                total = int(subset.shape[0])

                p1 = (num_ones + laplace_alpha) / (total + 2.0 * laplace_alpha)
                out[(v, ps, tuple(assignment))] = float(p1)

    return out


def conditional_log_prob(
    x: np.ndarray,
    v: int,
    parent_set: ParentSet,
    estimated_cpt: CPT,
) -> float:
    assignment = tuple(int(x[p]) for p in parent_set)
    p1 = estimated_cpt[(v, parent_set, assignment)]
    xv = int(x[v])
    p = p1 if xv == 1 else 1.0 - p1
    return math.log(max(p, 1e-300))


# ---------------------------------------------------------------------
# Interventions
# ---------------------------------------------------------------------

def generate_intervention_stream(
    n: int,
    T: int,
    rng: np.random.Generator,
    mode: str = "single_node",
    subset_prob: float = 0.25,
    include_observational_prob: float = 0.0,
) -> Tuple[List[ParentSet], List[Dict[int, int]]]:
    """
    Generate hard intervention targets and values.

    mode:
        "single_node": each non-observational intervention targets one node.
        "random_subset": each non-observational intervention targets a random nonempty subset.
    """
    targets: List[ParentSet] = []
    values: List[Dict[int, int]] = []

    for _ in range(T):
        if rng.random() < include_observational_prob:
            target = tuple()
        elif mode == "single_node":
            target = (int(rng.integers(n)),)
        elif mode == "random_subset":
            chosen = [v for v in range(n) if rng.random() < subset_prob]
            if len(chosen) == 0:
                chosen = [int(rng.integers(n))]
            target = tuple(sorted(chosen))
        else:
            raise ValueError(f"Unknown intervention mode: {mode}")

        value = {v: int(rng.integers(2)) for v in target}

        targets.append(target)
        values.append(value)

    return targets, values


# ---------------------------------------------------------------------
# Synthetic problem container
# ---------------------------------------------------------------------

@dataclass
class SyntheticOnlineProblem:
    n: int
    cpdag_edges: List[Edge]
    true_dag_edges: List[Edge]
    cpt: CPT
    observational_data: np.ndarray
    intervention_targets: List[ParentSet]
    intervention_values: List[Dict[int, int]]
    intervention_samples: np.ndarray
    candidate_parent_sets: Dict[int, List[ParentSet]]
    estimated_cpt: CPT


def make_synthetic_online_problem(
    n: int = 10,
    max_indegree: int = 3,
    num_observational_samples: int = 10_000,
    num_interventional_samples: int = 1_000,
    intervention_mode: str = "single_node",
    seed: int = 0,
    beta_concentration: float = 1.0,
    min_prob: float = 0.05,
    laplace_alpha: float = 1.0,
) -> SyntheticOnlineProblem:
    """
    Main factory.

    Generates:
        1. connected chordal skeleton;
        2. fully undirected CPDAG;
        3. true DAG sampled uniformly from the CPDAG's MEC;
        4. strictly positive binary CPTs;
        5. observational data;
        6. stream of hard interventional samples;
        7. observational estimates for every candidate parent set.
    """
    rng = np.random.default_rng(seed)

    max_clique_size = max_indegree + 1

    undirected_edges = generate_connected_chordal_skeleton(
        n=n,
        max_clique_size=max_clique_size,
        rng=rng,
    )

    cpdag_edges = cpdag_from_undirected_edges(n, undirected_edges)
    true_dag_edges = sample_true_dag_from_cpdag(cpdag_edges)

    cpt = sample_random_binary_cpts(
        n=n,
        dag_edges=true_dag_edges,
        rng=rng,
        beta_concentration=beta_concentration,
        min_prob=min_prob,
    )

    observational_data = sample_dataset(
        n=n,
        dag_edges=true_dag_edges,
        cpt=cpt,
        rng=rng,
        num_samples=num_observational_samples,
    )

    intervention_targets, intervention_values = generate_intervention_stream(
        n=n,
        T=num_interventional_samples,
        rng=rng,
        mode=intervention_mode,
    )

    intervention_samples = np.vstack(
        [
            sample_from_binary_bn(
                n=n,
                dag_edges=true_dag_edges,
                cpt=cpt,
                rng=rng,
                intervention_target=target,
                intervention_values=value,
            )
            for target, value in zip(intervention_targets, intervention_values)
        ]
    )

    candidate_parent_sets = possible_parent_sets_from_cpdag(
        n=n,
        cpdag_edges=cpdag_edges,
        max_indegree=max_indegree,
    )

    estimated_cpt = estimate_candidate_conditionals(
        data=observational_data,
        candidate_parent_sets=candidate_parent_sets,
        laplace_alpha=laplace_alpha,
    )

    return SyntheticOnlineProblem(
        n=n,
        cpdag_edges=cpdag_edges,
        true_dag_edges=true_dag_edges,
        cpt=cpt,
        observational_data=observational_data,
        intervention_targets=intervention_targets,
        intervention_values=intervention_values,
        intervention_samples=intervention_samples,
        candidate_parent_sets=candidate_parent_sets,
        estimated_cpt=estimated_cpt,
    )


# ---------------------------------------------------------------------
# Feeding the stream into WeightedMecSampler
# ---------------------------------------------------------------------

def initial_local_log_weights(
    candidate_parent_sets: Dict[int, List[ParentSet]],
) -> LocalLogWeights:
    return {
        (v, ps): 0.0
        for v, parent_sets in candidate_parent_sets.items()
        for ps in parent_sets
    }


def local_log_weights_to_entries(local_log_weights: LocalLogWeights) -> List[Tuple[int, ParentSet, float]]:
    return [
        (v, ps, float(log_w))
        for (v, ps), log_w in local_log_weights.items()
    ]


def update_local_log_weights_in_place(
    local_log_weights: LocalLogWeights,
    x: np.ndarray,
    intervention_target: Sequence[int],
    candidate_parent_sets: Dict[int, List[ParentSet]],
    estimated_cpt: CPT,
    eta: float = 1.0,
) -> None:
    target = set(intervention_target)

    for v, parent_sets in candidate_parent_sets.items():
        if v in target:
            continue

        for ps in parent_sets:
            local_log_weights[(v, ps)] += eta * conditional_log_prob(
                x=x,
                v=v,
                parent_set=ps,
                estimated_cpt=estimated_cpt,
            )


def interventional_log_loss_for_dag(
    dag_edges: Sequence[Edge],
    x: np.ndarray,
    intervention_target: Sequence[int],
    estimated_cpt: CPT,
    n: Optional[int] = None,
) -> float:
    if n is None:
        n = int(max(max(u, v) for u, v in dag_edges)) + 1 if dag_edges else len(x)

    parents = parents_from_dag_edges(n, dag_edges)
    target = set(intervention_target)

    loss = 0.0
    for v in range(n):
        if v in target:
            continue
        loss -= conditional_log_prob(
            x=x,
            v=v,
            parent_set=parents[v],
            estimated_cpt=estimated_cpt,
        )

    return loss


@dataclass
class OnlineRunResult:
    sampled_losses: np.ndarray
    cumulative_sampled_losses: np.ndarray
    sampled_dags: List[List[Edge]]
    log_partitions: np.ndarray
    final_local_log_weights: LocalLogWeights


def run_online_weighted_sampler(
    problem: SyntheticOnlineProblem,
    max_indegree: int,
    eta: float = 1.0,
    default_log_score: Optional[float] = None,
    num_rounds: Optional[int] = None,
) -> OnlineRunResult:
    """
    Basic online RWM loop.

    At each round:
        1. build WeightedMecSampler from current decomposable log-weights;
        2. sample D_t;
        3. evaluate interventional log-loss on x_t;
        4. update local weights using x_t.
    """
    T = problem.intervention_samples.shape[0] if num_rounds is None else num_rounds

    local_log_weights = initial_local_log_weights(problem.candidate_parent_sets)

    sampled_losses = []
    sampled_dags = []
    log_partitions = []

    for t in range(T):
        entries = local_log_weights_to_entries(local_log_weights)

        sampler = cp.WeightedMecSampler(
            problem.cpdag_edges,
            entries,
            max_indegree=max_indegree,
            num_vertices=problem.n,
            default_log_score=default_log_score,
        )

        dag_t = canonical_edges(sampler.sample_dag())
        x_t = problem.intervention_samples[t]
        I_t = problem.intervention_targets[t]

        loss_t = interventional_log_loss_for_dag(
            dag_edges=dag_t,
            x=x_t,
            intervention_target=I_t,
            estimated_cpt=problem.estimated_cpt,
            n=problem.n,
        )

        sampled_losses.append(loss_t)
        sampled_dags.append(dag_t)
        log_partitions.append(sampler.log_partition())

        update_local_log_weights_in_place(
            local_log_weights=local_log_weights,
            x=x_t,
            intervention_target=I_t,
            candidate_parent_sets=problem.candidate_parent_sets,
            estimated_cpt=problem.estimated_cpt,
            eta=eta,
        )

    sampled_losses_arr = np.asarray(sampled_losses, dtype=float)

    return OnlineRunResult(
        sampled_losses=sampled_losses_arr,
        cumulative_sampled_losses=np.cumsum(sampled_losses_arr),
        sampled_dags=sampled_dags,
        log_partitions=np.asarray(log_partitions, dtype=float),
        final_local_log_weights=local_log_weights,
    )


# ---------------------------------------------------------------------
# Diagnostics
# ---------------------------------------------------------------------

def posterior_edge_probabilities(
    cpdag_edges: Sequence[Edge],
    local_log_weights: LocalLogWeights,
    n: int,
    max_indegree: int,
    num_samples: int = 5_000,
    default_log_score: Optional[float] = None,
) -> Dict[Edge, float]:
    entries = local_log_weights_to_entries(local_log_weights)

    sampler = cp.WeightedMecSampler(
        list(cpdag_edges),
        entries,
        max_indegree=max_indegree,
        num_vertices=n,
        default_log_score=default_log_score,
    )

    counts: Dict[Edge, int] = {
        (i, j): 0
        for i in range(n)
        for j in range(n)
        if i != j
    }

    for _ in range(num_samples):
        dag = sampler.sample_dag()
        for edge in dag:
            counts[edge] += 1

    return {
        edge: count / num_samples
        for edge, count in counts.items()
        if count > 0
    }


def true_edge_indicator(n: int, true_dag_edges: Sequence[Edge]) -> Dict[Edge, int]:
    edge_set = set(true_dag_edges)
    return {
        (i, j): int((i, j) in edge_set)
        for i in range(n)
        for j in range(n)
        if i != j
    }


def make_binary_interventional_nll_scorer(problem):
    """
    Returns a dataset-specific scorer for SyntheticOnlineProblem.

    Signature:

        scorer(dag_edges, x, intervention_target) -> negative log-likelihood

    The evaluation code only sees this generic callable.
    """
    def scorer(dag_edges, x, intervention_target):
        return interventional_log_loss_for_dag(
            dag_edges=dag_edges,
            x=x,
            intervention_target=intervention_target,
            estimated_cpt=problem.estimated_cpt,
            n=problem.n,
        )

    return scorer