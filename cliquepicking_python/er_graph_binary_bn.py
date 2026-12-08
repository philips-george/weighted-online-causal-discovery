from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from synthetic_binary_bn import (
    Edge,
    ParentSet,
    SyntheticOnlineProblem,
    cpdag_from_undirected_edges,
    sample_random_binary_cpts,
    sample_dataset,
    sample_from_binary_bn,
    possible_parent_sets_from_cpdag,
    estimate_candidate_conditionals,
)


# ---------------------------------------------------------------------
# Graph utilities
# ---------------------------------------------------------------------

def skeleton_edges_from_dag_edges(dag_edges: Sequence[Edge]) -> List[Tuple[int, int]]:
    """
    Convert directed DAG edges to undirected skeleton edges.
    """
    return sorted({
        tuple(sorted((int(u), int(v))))
        for u, v in dag_edges
    })


def max_skeleton_degree(n: int, undirected_edges: Sequence[Tuple[int, int]]) -> int:
    deg = [0] * n

    for u, v in undirected_edges:
        deg[u] += 1
        deg[v] += 1

    return max(deg) if n > 0 else 0


def max_dag_indegree(n: int, dag_edges: Sequence[Edge]) -> int:
    indeg = [0] * n

    for _, v in dag_edges:
        indeg[v] += 1

    return max(indeg) if n > 0 else 0


def er_chordal_random_dag(
    n: int,
    edge_prob: float,
    rng: np.random.Generator,
    relabel: bool = True,
) -> List[Edge]:
    """
    Generate a connected random chordal/moral DAG using an ER-style parent
    sampling process followed by a fill-in step.

    Temporary construction order: 0, 1, ..., n-1.

    Step 1:
        For each i = 1, ..., n-1, choose

            max(1, Binomial(i, edge_prob))

        parents from {0, ..., i-1}, and add parent -> i.

        This guarantees connectedness of the skeleton.

    Step 2:
        Traverse vertices in reverse order. For each vertex i, connect all
        current predecessors of i by directed edges in the temporary order.

        This fill-in step makes the skeleton chordal/moral and removes
        unshielded colliders.

    Step 3:
        Optionally relabel vertices by a random permutation.

    Returns:
        List of directed edges of an acyclic DAG.
    """
    if n <= 0:
        raise ValueError("n must be positive.")

    if not (0.0 <= edge_prob <= 1.0):
        raise ValueError("edge_prob must lie in [0, 1].")

    edges: set[Edge] = set()

    # Initial connected ER-style DAG in the temporary topological order.
    for i in range(1, n):
        num_parents = int(max(1, rng.binomial(i, edge_prob)))
        num_parents = min(num_parents, i)

        parents = rng.choice(
            np.arange(i),
            size=num_parents,
            replace=False,
        )

        for p in parents:
            edges.add((int(p), int(i)))

    # Fill-in/chordalization step.
    for i in reversed(range(1, n)):
        preds = sorted({u for u, v in edges if v == i})

        for a_idx in range(len(preds)):
            for b_idx in range(a_idx + 1, len(preds)):
                j = preds[a_idx]
                k = preds[b_idx]

                # Keep the temporary topological orientation.
                edges.add((min(j, k), max(j, k)))

    if relabel:
        perm = rng.permutation(n)
        edges = {
            (int(perm[u]), int(perm[v]))
            for u, v in edges
        }

    return sorted(edges)


def complete_random_order_dag(
    n: int,
    rng: np.random.Generator,
    relabel: bool = True,
) -> List[Edge]:
    """
    Complete DAG under a random vertex order.

    This gives the complete-graph benchmark family.
    """
    if n <= 0:
        raise ValueError("n must be positive.")

    edges: set[Edge] = {
        (i, j)
        for i in range(n)
        for j in range(i + 1, n)
    }

    if relabel:
        perm = rng.permutation(n)
        edges = {
            (int(perm[u]), int(perm[v]))
            for u, v in edges
        }

    return sorted(edges)

def maximum_cardinality_search_order(
    n: int,
    undirected_edges: Sequence[Tuple[int, int]],
) -> List[int]:
    """
    Maximum cardinality search ordering.

    Used here to get a good greedy coloring order for chordal skeletons.
    """
    neighbors = [set() for _ in range(n)]

    for u, v in undirected_edges:
        neighbors[u].add(v)
        neighbors[v].add(u)

    unnumbered = set(range(n))
    weights = [0] * n
    order: List[int] = []

    while unnumbered:
        max_weight = max(weights[v] for v in unnumbered)
        candidates = [v for v in unnumbered if weights[v] == max_weight]
        v = min(candidates)

        order.append(v)
        unnumbered.remove(v)

        for u in neighbors[v]:
            if u in unnumbered:
                weights[u] += 1

    return order


def greedy_coloring_intervention_targets(
    n: int,
    undirected_edges: Sequence[Tuple[int, int]],
) -> List[ParentSet]:
    """
    Build intervention target sets from a greedy coloring of the skeleton.

    Each color class is one intervention target. Since adjacent vertices have
    different colors, every skeleton edge is separated by at least one target.
    """
    neighbors = [set() for _ in range(n)]

    for u, v in undirected_edges:
        neighbors[u].add(v)
        neighbors[v].add(u)

    mcs_order = maximum_cardinality_search_order(n, undirected_edges)
    coloring_order = list(reversed(mcs_order))

    color_of: Dict[int, int] = {}

    for v in coloring_order:
        used_neighbor_colors = {
            color_of[u]
            for u in neighbors[v]
            if u in color_of
        }

        c = 0
        while c in used_neighbor_colors:
            c += 1

        color_of[v] = c

    color_classes: Dict[int, List[int]] = defaultdict(list)

    for v, c in color_of.items():
        color_classes[c].append(v)

    return [
        tuple(sorted(nodes))
        for _, nodes in sorted(color_classes.items())
    ]


def make_intervention_target_pool(
    n: int,
    undirected_edges: Sequence[Tuple[int, int]],
    target_style: str = "coloring",
) -> List[ParentSet]:
    """
    Construct a pool of intervention targets.

    target_style:
        "coloring":
            color-class interventions from a separating system.

        "atomic" or "single_node":
            singleton interventions {0}, ..., {n-1}.
    """
    if target_style == "coloring":
        return greedy_coloring_intervention_targets(
            n=n,
            undirected_edges=undirected_edges,
        )

    if target_style in {"atomic", "single_node"}:
        return [(v,) for v in range(n)]

    raise ValueError(f"Unknown target_style: {target_style}")


def generate_intervention_stream_from_target_pool(
    target_pool: Sequence[ParentSet],
    T: int,
    rng: np.random.Generator,
    value_mode: str = "one",
) -> Tuple[List[ParentSet], List[Dict[int, int]]]:
    """
    Sample intervention targets from a target pool.

    value_mode:
        "one":
            set all intervened binary variables to 1.

        "zero":
            set all intervened binary variables to 0.

        "random":
            independently random binary intervention values.
    """
    if len(target_pool) == 0:
        raise ValueError("target_pool is empty.")

    targets: List[ParentSet] = []
    values: List[Dict[int, int]] = []

    for _ in range(T):
        target = tuple(target_pool[int(rng.integers(len(target_pool)))])

        if value_mode == "one":
            value = {v: 1 for v in target}
        elif value_mode == "zero":
            value = {v: 0 for v in target}
        elif value_mode == "random":
            value = {v: int(rng.integers(2)) for v in target}
        else:
            raise ValueError(f"Unknown value_mode: {value_mode}")

        targets.append(target)
        values.append(value)

    return targets, values

def make_er_graph_online_problem(
    n: int = 10,
    edge_prob: float = 0.1,
    num_observational_samples: int = 20_000,
    num_interventional_samples: int = 1_000,
    seed: int = 0,
    graph_family: str = "er_chordal",
    target_style: str = "coloring",
    intervention_value_mode: str = "one",
    candidate_max_indegree: Optional[int] = None,
    beta_concentration: float = 1.0,
    min_prob: float = 0.05,
    laplace_alpha: float = 1.0,
) -> SyntheticOnlineProblem:
    """
    Generate a binary-BN online intervention problem on an ER-style graph.

    graph_family:
        "er_chordal":
            connected random chordal/moral DAG generated from an ER-style
            parent sampling process.

        "complete":
            complete DAG under a random vertex order.

    target_style:
        "coloring":
            intervention targets are color classes of the skeleton.

        "atomic" or "single_node":
            intervention targets are singleton nodes.

    intervention_value_mode:
        "one":
            hard intervention setting all targeted variables to 1.

        "zero":
            hard intervention setting all targeted variables to 0.

        "random":
            hard intervention with independently random binary target values.

    candidate_max_indegree:
        Maximum parent-set size used by the weighted sampler. If None, this is
        set to the maximum skeleton degree, so no valid DAG extension is excluded
        by the parent-set-size filter.
    """
    rng = np.random.default_rng(seed)

    if graph_family == "er_chordal":
        true_dag_edges = er_chordal_random_dag(
            n=n,
            edge_prob=edge_prob,
            rng=rng,
            relabel=True,
        )
    elif graph_family == "complete":
        true_dag_edges = complete_random_order_dag(
            n=n,
            rng=rng,
            relabel=True,
        )
    else:
        raise ValueError(f"Unknown graph_family: {graph_family}")

    undirected_edges = skeleton_edges_from_dag_edges(true_dag_edges)
    cpdag_edges = cpdag_from_undirected_edges(n, undirected_edges)

    if candidate_max_indegree is None:
        candidate_max_indegree = max_skeleton_degree(
            n=n,
            undirected_edges=undirected_edges,
        )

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

    target_pool = make_intervention_target_pool(
        n=n,
        undirected_edges=undirected_edges,
        target_style=target_style,
    )

    intervention_targets, intervention_values = generate_intervention_stream_from_target_pool(
        target_pool=target_pool,
        T=num_interventional_samples,
        rng=rng,
        value_mode=intervention_value_mode,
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
        max_indegree=candidate_max_indegree,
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

def make_er_graph_problem_suite(
    n: int,
    edge_prob: float,
    num_graphs: int,
    num_observational_samples: int,
    num_interventional_samples: int,
    base_seed: int = 0,
    graph_family: str = "er_chordal",
    target_style: str = "coloring",
    intervention_value_mode: str = "one",
    candidate_max_indegree: Optional[int] = None,
    beta_concentration: float = 1.0,
    min_prob: float = 0.05,
    laplace_alpha: float = 1.0,
) -> List[SyntheticOnlineProblem]:
    problems: List[SyntheticOnlineProblem] = []

    for i in range(num_graphs):
        problem = make_er_graph_online_problem(
            n=n,
            edge_prob=edge_prob,
            num_observational_samples=num_observational_samples,
            num_interventional_samples=num_interventional_samples,
            seed=base_seed + i,
            graph_family=graph_family,
            target_style=target_style,
            intervention_value_mode=intervention_value_mode,
            candidate_max_indegree=candidate_max_indegree,
            beta_concentration=beta_concentration,
            min_prob=min_prob,
            laplace_alpha=laplace_alpha,
        )

        problems.append(problem)

    return problems