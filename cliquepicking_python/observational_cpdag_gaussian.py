from __future__ import annotations

from dataclasses import replace
from typing import Any, Dict, List, Optional, Sequence, Tuple
from itertools import combinations
import numpy as np
import pandas as pd
import cliquepicking as cp

from synthetic_binary_bn import Edge, ParentSet, possible_parent_sets_from_cpdag

from er_graph_gaussian_bn import (
    GaussianOnlineProblem,
    estimate_gaussian_conditionals,
)

from gaussian_discovery_baselines import adjacency_matrix_to_cpdag_edge_list

def estimate_cpdag_from_observational_data_gies(
    observational_data: np.ndarray,
    debug: int = 0,
) -> Tuple[List[Edge], Dict[str, Any]]:
    """
    Estimate a CPDAG from observational Gaussian data using gies.fit_bic
    with a single observational environment.

    Returns:
        cpdag_edges:
            Edge-list convention used by cliquepicking:
                directed i -> j: include (i, j)
                undirected i - j: include both (i, j), (j, i)

        metadata:
            Raw adjacency matrix and score.
    """
    try:
        import gies
    except ImportError as e:
        raise ImportError(
            "Could not import gies. Install it with: pip install gies"
        ) from e

    data_envs = [observational_data]
    intervention_targets = [[]]

    estimate_cpdag_adj, score = gies.fit_bic(
        data_envs,
        intervention_targets,
        debug=debug,
    )

    cpdag_edges = adjacency_matrix_to_cpdag_edge_list(estimate_cpdag_adj)

    return cpdag_edges, {
        "estimate_cpdag_adj": estimate_cpdag_adj,
        "score": float(score),
    }

def cpdag_skeleton_edges(cpdag_edges: Sequence[Edge]) -> set[Tuple[int, int]]:
    edge_set = set((int(u), int(v)) for u, v in cpdag_edges)

    return {
        tuple(sorted((u, v)))
        for u, v in edge_set
        if u != v
    }


def cpdag_directed_edges(cpdag_edges: Sequence[Edge]) -> set[Edge]:
    edge_set = set((int(u), int(v)) for u, v in cpdag_edges)

    return {
        (u, v)
        for u, v in edge_set
        if u != v and (v, u) not in edge_set
    }


def cpdag_undirected_edges(cpdag_edges: Sequence[Edge]) -> set[Tuple[int, int]]:
    edge_set = set((int(u), int(v)) for u, v in cpdag_edges)

    return {
        tuple(sorted((u, v)))
        for u, v in edge_set
        if u != v and (v, u) in edge_set
    }


def compare_cpdags(
    true_cpdag_edges: Sequence[Edge],
    estimated_cpdag_edges: Sequence[Edge],
) -> Dict[str, Any]:
    """
    Compare true and estimated CPDAGs using skeleton and orientation diagnostics.

    For our ER/chordal generator, the true CPDAG is usually the fully
    undirected chordal skeleton, so skeleton recovery is the most important
    diagnostic.
    """
    true_skel = cpdag_skeleton_edges(true_cpdag_edges)
    est_skel = cpdag_skeleton_edges(estimated_cpdag_edges)

    true_dir = cpdag_directed_edges(true_cpdag_edges)
    est_dir = cpdag_directed_edges(estimated_cpdag_edges)

    true_undir = cpdag_undirected_edges(true_cpdag_edges)
    est_undir = cpdag_undirected_edges(estimated_cpdag_edges)

    missing_skeleton_edges = sorted(true_skel - est_skel)
    extra_skeleton_edges = sorted(est_skel - true_skel)

    missing_directed_edges = sorted(true_dir - est_dir)
    extra_directed_edges = sorted(est_dir - true_dir)

    return {
        "true_num_skeleton_edges": len(true_skel),
        "estimated_num_skeleton_edges": len(est_skel),
        "skeleton_shd": len(true_skel ^ est_skel),
        "missing_skeleton_edges": missing_skeleton_edges,
        "extra_skeleton_edges": extra_skeleton_edges,

        "true_num_directed_edges": len(true_dir),
        "estimated_num_directed_edges": len(est_dir),
        "directed_edge_symmetric_difference": len(true_dir ^ est_dir),
        "missing_directed_edges": missing_directed_edges,
        "extra_directed_edges": extra_directed_edges,

        "true_num_undirected_edges": len(true_undir),
        "estimated_num_undirected_edges": len(est_undir),
        "undirected_edge_symmetric_difference": len(true_undir ^ est_undir),
    }


def print_cpdag_diagnostics(diagnostics: Dict[str, Any]) -> None:
    print("CPDAG diagnostics")
    print("-----------------")
    print("true skeleton edges:", diagnostics["true_num_skeleton_edges"])
    print("estimated skeleton edges:", diagnostics["estimated_num_skeleton_edges"])
    print("skeleton SHD:", diagnostics["skeleton_shd"])
    print()
    print("true directed edges:", diagnostics["true_num_directed_edges"])
    print("estimated directed edges:", diagnostics["estimated_num_directed_edges"])
    print("directed-edge symmetric difference:", diagnostics["directed_edge_symmetric_difference"])
    print()
    print("true undirected edges:", diagnostics["true_num_undirected_edges"])
    print("estimated undirected edges:", diagnostics["estimated_num_undirected_edges"])
    print("undirected-edge symmetric difference:", diagnostics["undirected_edge_symmetric_difference"])

def max_possible_parent_set_size_from_cpdag(
    n: int,
    cpdag_edges: Sequence[Edge],
) -> int:
    """
    Conservative upper bound on possible parent-set size induced by a CPDAG:
    directed parents plus undirected neighbors.
    """
    edge_set = set((int(u), int(v)) for u, v in cpdag_edges)

    max_size = 0

    for v in range(n):
        possible_parents = set()

        for u in range(n):
            if u == v:
                continue

            # Directed u -> v.
            if (u, v) in edge_set and (v, u) not in edge_set:
                possible_parents.add(u)

            # Undirected u - v.
            if (u, v) in edge_set and (v, u) in edge_set:
                possible_parents.add(u)

        max_size = max(max_size, len(possible_parents))

    return max_size


def make_observationally_estimated_cpdag_problem(
    problem: GaussianOnlineProblem,
    candidate_max_indegree: Optional[int] = None,
    ridge_lambda: float = 1e-6,
    min_sigma2: float = 1e-6,
    gies_debug: int = 0,
    validate_sampler: bool = True,
) -> Tuple[GaussianOnlineProblem, Dict[str, Any]]:
    """
    Replace problem.cpdag_edges by a CPDAG estimated from observational data.

    The data-generating true DAG, intervention samples, and observational data
    remain unchanged. Only the CPDAG/MEC supplied to RWM changes.
    """
    oracle_cpdag_edges = list(problem.cpdag_edges)

    estimated_cpdag_edges, estimate_metadata = estimate_cpdag_from_observational_data_gies(
        observational_data=problem.observational_data,
        debug=gies_debug,
    )

    if candidate_max_indegree is None:
        candidate_max_indegree = max_possible_parent_set_size_from_cpdag(
            n=problem.n,
            cpdag_edges=estimated_cpdag_edges,
        )

    candidate_parent_sets = possible_parent_sets_from_general_cpdag(
        n=problem.n,
        cpdag_edges=estimated_cpdag_edges,
        max_indegree=candidate_max_indegree,
    )

    local_gaussian_models = estimate_gaussian_conditionals(
        data=problem.observational_data,
        candidate_parent_sets=candidate_parent_sets,
        ridge_lambda=ridge_lambda,
        min_sigma2=min_sigma2,
    )

    estimated_problem = replace(
        problem,
        cpdag_edges=estimated_cpdag_edges,
        candidate_parent_sets=candidate_parent_sets,
        local_gaussian_models=local_gaussian_models,
    )

    diagnostics = compare_cpdags(
        true_cpdag_edges=oracle_cpdag_edges,
        estimated_cpdag_edges=estimated_cpdag_edges,
    )

    diagnostics.update(
        {
            "candidate_max_indegree": candidate_max_indegree,
            "num_candidate_parent_sets": sum(
                len(psets)
                for psets in candidate_parent_sets.values()
            ),
            "gies_observational_score": estimate_metadata["score"],
            "estimated_cpdag_adj": estimate_metadata["estimate_cpdag_adj"],
        }
    )

    if validate_sampler:
        try:
            # Initial all-zero weights.
            entries = [
                (v, ps, 0.0)
                for v, parent_sets in candidate_parent_sets.items()
                for ps in parent_sets
            ]

            sampler = cp.WeightedMecSampler(
                estimated_problem.cpdag_edges,
                entries,
                max_indegree=candidate_max_indegree,
                num_vertices=estimated_problem.n,
                default_log_score=None,
            )

            diagnostics["sampler_log_partition_initial"] = float(sampler.log_partition())
            diagnostics["sampler_validation_ok"] = True

        except Exception as e:
            diagnostics["sampler_validation_ok"] = False
            diagnostics["sampler_validation_error"] = repr(e)

    return estimated_problem, diagnostics

def possible_parent_sets_from_general_cpdag(
    n: int,
    cpdag_edges: Sequence[Edge],
    max_indegree: int,
) -> Dict[int, List[ParentSet]]:
    """
    Candidate parent sets for a general CPDAG.

    For node v:
        compulsory parents = directed CPDAG parents u -> v
        optional parents   = undirected CPDAG neighbours u - v

    Candidate parent sets are:

        compulsory_parents union S

    where S is any subset of optional parents that respects max_indegree.

    This may include locally possible parent sets that are not globally feasible,
    but that is fine: the weighted sampler will only realize globally valid DAGs.
    """
    edge_set = set((int(u), int(v)) for u, v in cpdag_edges)

    candidate_parent_sets: Dict[int, List[ParentSet]] = {}

    for v in range(n):
        directed_parents = []
        undirected_neighbors = []

        for u in range(n):
            if u == v:
                continue

            has_u_to_v = (u, v) in edge_set
            has_v_to_u = (v, u) in edge_set

            if has_u_to_v and not has_v_to_u:
                directed_parents.append(u)

            elif has_u_to_v and has_v_to_u:
                undirected_neighbors.append(u)

        directed_parents = tuple(sorted(directed_parents))
        undirected_neighbors = sorted(undirected_neighbors)

        remaining_budget = max_indegree - len(directed_parents)

        if remaining_budget < 0:
            candidate_parent_sets[v] = []
            continue

        parent_sets = []

        for k in range(remaining_budget + 1):
            for subset in combinations(undirected_neighbors, k):
                ps = tuple(sorted(directed_parents + tuple(subset)))
                parent_sets.append(ps)

        candidate_parent_sets[v] = sorted(set(parent_sets))

    return candidate_parent_sets

