from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple

import math
import subprocess
import tempfile

import numpy as np
import pandas as pd

import cliquepicking as cp


Edge = Tuple[int, int]
ParentSet = Tuple[int, ...]


# ---------------------------------------------------------------------
# Progress bar
# ---------------------------------------------------------------------


try:
    from tqdm import tqdm
except Exception:
    def tqdm(iterable=None, *args, **kwargs):
        return iterable


# ---------------------------------------------------------------------
# Basic utilities
# ---------------------------------------------------------------------


def logsumexp(xs: Sequence[float]) -> float:
    xs = list(xs)
    if len(xs) == 0:
        return -math.inf

    m = max(xs)
    if not math.isfinite(m):
        return -math.inf

    return m + math.log(sum(math.exp(x - m) for x in xs))


def logmeanexp(xs: Sequence[float]) -> float:
    xs = list(xs)
    if len(xs) == 0:
        return -math.inf

    return logsumexp(xs) - math.log(len(xs))


def canonical_parent_set(parents: Iterable[int]) -> ParentSet:
    return tuple(sorted(set(int(p) for p in parents)))


def parents_from_dag_edges(
    dag_edges: Sequence[Edge],
    n: int,
) -> Dict[int, ParentSet]:
    parents = {v: [] for v in range(n)}

    for u, v in dag_edges:
        parents[int(v)].append(int(u))

    return {
        v: canonical_parent_set(parents[v])
        for v in range(n)
    }


def canonical_dag(dag_edges: Sequence[Edge]) -> Tuple[Edge, ...]:
    return tuple(sorted((int(u), int(v)) for u, v in dag_edges))


def cpdag_from_undirected_skeleton(
    skeleton_edges: Sequence[Tuple[int, int]],
) -> List[Edge]:
    """
    Convert an undirected skeleton into the CPDAG edge-list convention used
    by cliquepicking: undirected u--v is represented as both u->v and v->u.
    """
    cpdag_edges: List[Edge] = []

    for u, v in skeleton_edges:
        u = int(u)
        v = int(v)
        if u == v:
            continue

        cpdag_edges.append((u, v))
        cpdag_edges.append((v, u))

    return sorted(set(cpdag_edges))


def complete_undirected_skeleton(n: int) -> List[Tuple[int, int]]:
    return [
        (i, j)
        for i in range(n)
        for j in range(i + 1, n)
    ]


def possible_parent_sets_from_general_cpdag(
    n: int,
    cpdag_edges: Sequence[Edge],
    max_indegree: int,
) -> Dict[int, List[ParentSet]]:
    """
    Parent sets compatible with a CPDAG, ignoring global acyclicity because
    cliquepicking enforces that when sampling DAG extensions.

    Directed parents in the CPDAG are always included. For undirected
    neighbours, all subsets up to the remaining indegree budget are allowed.
    """
    edge_set = set((int(u), int(v)) for u, v in cpdag_edges)

    candidate_parent_sets: Dict[int, List[ParentSet]] = {}

    for v in range(n):
        directed_parents: List[int] = []
        undirected_neighbours: List[int] = []

        for u in range(n):
            if u == v:
                continue

            has_u_to_v = (u, v) in edge_set
            has_v_to_u = (v, u) in edge_set

            if has_u_to_v and not has_v_to_u:
                directed_parents.append(u)
            elif has_u_to_v and has_v_to_u:
                undirected_neighbours.append(u)

        directed_parents = sorted(set(directed_parents))
        undirected_neighbours = sorted(set(undirected_neighbours))

        remaining = max_indegree - len(directed_parents)

        if remaining < 0:
            candidate_parent_sets[v] = []
            continue

        parent_sets: List[ParentSet] = []

        for k in range(remaining + 1):
            for subset in combinations(undirected_neighbours, k):
                ps = canonical_parent_set(tuple(directed_parents) + tuple(subset))
                parent_sets.append(ps)

        candidate_parent_sets[v] = sorted(set(parent_sets))

    return candidate_parent_sets


def local_log_weights_to_entries(
    local_log_weights: Dict[Tuple[int, ParentSet], float],
) -> List[Tuple[int, List[int], float]]:
    return [
        (int(v), list(ps), float(log_w))
        for (v, ps), log_w in local_log_weights.items()
    ]


def log_weight_of_dag(
    dag_edges: Sequence[Edge],
    local_log_weights: Dict[Tuple[int, ParentSet], float],
    n: int,
) -> float:
    parents = parents_from_dag_edges(dag_edges, n)

    total = 0.0

    for v in range(n):
        key = (v, parents[v])

        if key not in local_log_weights:
            return -math.inf

        total += local_log_weights[key]

    return float(total)


# ---------------------------------------------------------------------
# Sachs data encoding
# ---------------------------------------------------------------------


@dataclass
class SachsDiscreteData:
    nodes: List[str]
    node_to_idx: Dict[str, int]
    idx_to_node: Dict[int, str]

    x: np.ndarray
    intervention_targets: List[ParentSet]

    levels: Dict[str, List[Any]]
    level_to_code: Dict[str, Dict[Any, int]]
    code_to_level: Dict[str, Dict[int, Any]]

    raw: pd.DataFrame


def default_sachs_nodes() -> List[str]:
    return [
        "Raf", "Mek", "Plcg", "PIP2", "PIP3", "Erk",
        "Akt", "PKA", "PKC", "P38", "Jnk",
    ]


def default_sachs_int_to_node(nodes: Sequence[str]) -> Dict[int, str]:
    """
    Default mapping used in the bnlearn Sachs discussion:
        1 -> first node, ..., 11 -> eleventh node.
    """
    return {i + 1: str(node) for i, node in enumerate(nodes)}


def encode_sachs_dataframe(
    sachs: pd.DataFrame,
    *,
    nodes: Optional[List[str]] = None,
    int_column: str = "INT",
    int_to_node: Optional[Dict[int, str]] = None,
) -> SachsDiscreteData:
    """
    Encode the bnlearn Sachs discrete data into integer codes.

    The INT column is treated as intervention metadata, not as a BN node.
    """
    if nodes is None:
        nodes = default_sachs_nodes()

    missing = [c for c in nodes + [int_column] if c not in sachs.columns]
    if missing:
        raise ValueError(f"Missing required Sachs columns: {missing}")

    if int_to_node is None:
        int_to_node = default_sachs_int_to_node(nodes)

    node_to_idx = {node: i for i, node in enumerate(nodes)}
    idx_to_node = {i: node for node, i in node_to_idx.items()}

    levels: Dict[str, List[Any]] = {}
    level_to_code: Dict[str, Dict[Any, int]] = {}
    code_to_level: Dict[str, Dict[int, Any]] = {}

    x_cols: List[np.ndarray] = []

    for node in nodes:
        vals = list(pd.Series(sachs[node]).dropna().unique())
        vals = sorted(vals)

        levels[node] = vals
        level_to_code[node] = {val: i for i, val in enumerate(vals)}
        code_to_level[node] = {i: val for val, i in level_to_code[node].items()}

        x_cols.append(sachs[node].map(level_to_code[node]).to_numpy(dtype=int))

    x = np.column_stack(x_cols).astype(int)

    intervention_targets: List[ParentSet] = []

    for val in sachs[int_column].to_numpy():
        if pd.isna(val):
            intervention_targets.append(())
            continue

        int_val = int(val)

        if int_val in int_to_node:
            node = int_to_node[int_val]
            intervention_targets.append((node_to_idx[node],))
        else:
            # Treat unknown / zero intervention codes as observational.
            intervention_targets.append(())

    return SachsDiscreteData(
        nodes=nodes,
        node_to_idx=node_to_idx,
        idx_to_node=idx_to_node,
        x=x,
        intervention_targets=intervention_targets,
        levels=levels,
        level_to_code=level_to_code,
        code_to_level=code_to_level,
        raw=sachs.copy(),
    )


# ---------------------------------------------------------------------
# Target utilities
# ---------------------------------------------------------------------


def _target_name(data: SachsDiscreteData, target: ParentSet) -> str:
    target = canonical_parent_set(target)

    if len(target) == 0:
        return "observational"

    return "+".join(data.idx_to_node[int(v)] for v in target)


def _normalise_heldout_targets(
    data: SachsDiscreteData,
    heldout_targets: Optional[Sequence[Any]],
) -> List[ParentSet]:
    observed_targets = sorted(
        set(canonical_parent_set(t) for t in data.intervention_targets),
        key=lambda t: (len(t), t),
    )

    observed_nonempty_targets = [t for t in observed_targets if len(t) > 0]

    if heldout_targets is None:
        return observed_nonempty_targets

    out: List[ParentSet] = []

    for target in heldout_targets:
        if isinstance(target, str):
            if target not in data.node_to_idx:
                raise ValueError(f"Unknown Sachs node name: {target}")
            out.append((data.node_to_idx[target],))

        elif isinstance(target, int):
            out.append((int(target),))

        else:
            out.append(canonical_parent_set(target))

    return out


def _indices_by_target(
    data: SachsDiscreteData,
) -> Dict[ParentSet, List[int]]:
    groups: Dict[ParentSet, List[int]] = {}

    for i, target in enumerate(data.intervention_targets):
        target = canonical_parent_set(target)
        groups.setdefault(target, []).append(int(i))

    return groups


def sachs_target_count_table(data: SachsDiscreteData) -> pd.DataFrame:
    groups = _indices_by_target(data)

    rows = []

    for target, idxs in sorted(groups.items(), key=lambda kv: (len(kv[0]), kv[0])):
        rows.append(
            {
                "target_tuple": target,
                "target_name": _target_name(data, target),
                "num_rows": len(idxs),
            }
        )

    return pd.DataFrame(rows)


def _make_nested_training_indices_by_budget(
    *,
    data: SachsDiscreteData,
    heldout_target: ParentSet,
    budgets: Sequence[int],
    rng: np.random.Generator,
    budget_mode: str = "total",
    include_empty_target_train: bool = True,
) -> Dict[int, List[int]]:
    """
    Produce nested training subsets for one held-out target and one replicate.

    budget_mode="total":
        budget = total number of non-held-out interventional rows.

    budget_mode="per_target":
        budget = number of rows per non-held-out intervention target.

    Empty/observational-target rows, if present, can optionally be included
    in every training set and are not counted against the budget.
    """
    heldout_target = canonical_parent_set(heldout_target)
    budgets = sorted(int(b) for b in budgets)

    groups = _indices_by_target(data)

    empty_rows = groups.get((), [])

    nonheldout_interventional_groups = {
        t: idxs
        for t, idxs in groups.items()
        if len(t) > 0 and t != heldout_target
    }

    train_by_budget: Dict[int, List[int]] = {}

    if budget_mode == "total":
        pool: List[int] = []

        for idxs in nonheldout_interventional_groups.values():
            pool.extend(idxs)

        pool = list(pool)
        rng.shuffle(pool)

        for b in budgets:
            chosen = pool[: min(int(b), len(pool))]

            if include_empty_target_train:
                train_indices = list(empty_rows) + list(chosen)
            else:
                train_indices = list(chosen)

            train_by_budget[int(b)] = sorted(set(int(i) for i in train_indices))

    elif budget_mode == "per_target":
        shuffled_by_target: Dict[ParentSet, List[int]] = {}

        for t, idxs in nonheldout_interventional_groups.items():
            idxs = list(idxs)
            rng.shuffle(idxs)
            shuffled_by_target[t] = idxs

        for b in budgets:
            chosen: List[int] = []

            for idxs in shuffled_by_target.values():
                chosen.extend(idxs[: min(int(b), len(idxs))])

            if include_empty_target_train:
                train_indices = list(empty_rows) + list(chosen)
            else:
                train_indices = list(chosen)

            train_by_budget[int(b)] = sorted(set(int(i) for i in train_indices))

    else:
        raise ValueError(
            f"Unknown budget_mode={budget_mode!r}. "
            "Use 'total' or 'per_target'."
        )

    return train_by_budget


# ---------------------------------------------------------------------
# Discrete intervention-aware local scoring
# ---------------------------------------------------------------------


class DiscreteInterventionalLocalScorer:
    """
    Dirichlet-smoothed prequential local likelihood.

    For each candidate family v <- Pa(v), we maintain counts of

        X_v | X_Pa(v)

    using only rows in which v is not experimentally manipulated.

    The online update adds

        log p_t(x_v | x_Pa(v))

    to the local family score, then updates the corresponding count.
    """

    def __init__(
        self,
        *,
        x: np.ndarray,
        intervention_targets: Sequence[ParentSet],
        candidate_parent_sets: Dict[int, List[ParentSet]],
        num_levels: Sequence[int],
        iss: float = 1.0,
    ):
        self.x = np.asarray(x, dtype=int)
        self.intervention_targets = [
            canonical_parent_set(t)
            for t in intervention_targets
        ]
        self.candidate_parent_sets = candidate_parent_sets
        self.num_levels = list(int(r) for r in num_levels)
        self.iss = float(iss)

        self.n = self.x.shape[1]

        self.local_log_weights: Dict[Tuple[int, ParentSet], float] = {}
        self.counts: Dict[Tuple[int, ParentSet], Dict[Tuple[int, ...], np.ndarray]] = {}

        for v in range(self.n):
            for ps in candidate_parent_sets[v]:
                ps = canonical_parent_set(ps)
                self.local_log_weights[(v, ps)] = 0.0
                self.counts[(v, ps)] = {}

    def _q_parent_configs(self, ps: ParentSet) -> int:
        q = 1

        for p in ps:
            q *= self.num_levels[p]

        return int(q)

    def _config(self, row: np.ndarray, ps: ParentSet) -> Tuple[int, ...]:
        return tuple(int(row[p]) for p in ps)

    def predictive_log_prob(
        self,
        *,
        v: int,
        ps: ParentSet,
        row: np.ndarray,
    ) -> float:
        ps = canonical_parent_set(ps)
        key = (int(v), ps)

        if key not in self.counts:
            return -math.inf

        y = int(row[v])
        r = self.num_levels[v]
        q = self._q_parent_configs(ps)

        alpha_cell = self.iss / (q * r)
        alpha_total = self.iss / q

        cfg = self._config(row, ps)
        counts_cfg = self.counts[key].get(cfg)

        if counts_cfg is None:
            numerator = alpha_cell
            denominator = alpha_total
        else:
            numerator = counts_cfg[y] + alpha_cell
            denominator = counts_cfg.sum() + alpha_total

        return float(math.log(numerator / denominator))

    def add_training_row(
        self,
        row_idx: int,
        *,
        update_scores: bool = True,
        update_counts: bool = True,
    ) -> None:
        row = self.x[row_idx]
        target = set(self.intervention_targets[row_idx])

        for v in range(self.n):
            if v in target:
                continue

            for ps in self.candidate_parent_sets[v]:
                ps = canonical_parent_set(ps)
                key = (v, ps)

                if update_scores:
                    lp = self.predictive_log_prob(v=v, ps=ps, row=row)
                    self.local_log_weights[key] += lp

                if update_counts:
                    cfg = self._config(row, ps)

                    if cfg not in self.counts[key]:
                        self.counts[key][cfg] = np.zeros(self.num_levels[v], dtype=float)

                    self.counts[key][cfg][int(row[v])] += 1.0

    def add_training_rows(
        self,
        row_indices: Sequence[int],
    ) -> None:
        for idx in row_indices:
            self.add_training_row(int(idx))

    def nll_for_dag_on_row(
        self,
        dag_edges: Sequence[Edge],
        row_idx: int,
        *,
        score_manipulated_nodes: bool = False,
    ) -> Tuple[float, int]:
        row = self.x[row_idx]
        target = set(self.intervention_targets[row_idx])
        parents = parents_from_dag_edges(dag_edges, self.n)

        total_nll = 0.0
        scored = 0

        for v in range(self.n):
            if (not score_manipulated_nodes) and (v in target):
                continue

            lp = self.predictive_log_prob(v=v, ps=parents[v], row=row)

            if not math.isfinite(lp):
                return math.inf, scored

            total_nll -= lp
            scored += 1

        return float(total_nll), int(scored)

    def copy_local_log_weights(self) -> Dict[Tuple[int, ParentSet], float]:
        return dict(self.local_log_weights)


# ---------------------------------------------------------------------
# Posterior sampling and RWM evaluation
# ---------------------------------------------------------------------


def make_weighted_sampler(
    *,
    cpdag_edges: Sequence[Edge],
    local_log_weights: Dict[Tuple[int, ParentSet], float],
    max_indegree: int,
    n: int,
    default_log_score: Optional[float] = None,
):
    entries = local_log_weights_to_entries(local_log_weights)

    return cp.WeightedMecSampler(
        list(cpdag_edges),
        entries,
        int(max_indegree),
        num_vertices=int(n),
        default_log_score=default_log_score,
    )


def sample_weighted_dags(
    *,
    cpdag_edges: Sequence[Edge],
    local_log_weights: Dict[Tuple[int, ParentSet], float],
    max_indegree: int,
    n: int,
    num_samples: int,
    default_log_score: Optional[float] = None,
) -> List[List[Edge]]:
    sampler = make_weighted_sampler(
        cpdag_edges=cpdag_edges,
        local_log_weights=local_log_weights,
        max_indegree=max_indegree,
        n=n,
        default_log_score=default_log_score,
    )

    return [
        list(sampler.sample_dag())
        for _ in range(num_samples)
    ]


def choose_sampled_map_dag(
    sampled_dags: Sequence[Sequence[Edge]],
    local_log_weights: Dict[Tuple[int, ParentSet], float],
    n: int,
) -> List[Edge]:
    best_dag = None
    best_log_w = -math.inf

    for dag in sampled_dags:
        lw = log_weight_of_dag(dag, local_log_weights, n)

        if lw > best_log_w:
            best_log_w = lw
            best_dag = list(dag)

    if best_dag is None:
        raise ValueError("No sampled DAGs supplied.")

    return best_dag


@dataclass
class SachsPredictiveEvaluation:
    summary: pd.DataFrame
    per_row: pd.DataFrame
    sampled_map_dag: List[Edge]
    metadata: Dict[str, Any]


def evaluate_sachs_posterior_predictive(
    *,
    scorer: DiscreteInterventionalLocalScorer,
    test_indices: Sequence[int],
    posterior_dags: Sequence[Sequence[Edge]],
    sampled_map_dag: Sequence[Edge],
    score_manipulated_nodes: bool = False,
) -> SachsPredictiveEvaluation:
    rows: List[Dict[str, Any]] = []

    for row_idx in test_indices:
        row_idx = int(row_idx)

        # Posterior mixture.
        logps = []
        scored_nodes_values = []

        for dag in posterior_dags:
            nll, scored = scorer.nll_for_dag_on_row(
                dag,
                row_idx,
                score_manipulated_nodes=score_manipulated_nodes,
            )
            logps.append(-nll)
            scored_nodes_values.append(scored)

        mixture_logp = logmeanexp(logps)
        mixture_nll = -mixture_logp
        scored_nodes = int(scored_nodes_values[0])

        # Posterior expected DAG NLL.
        expected_nll = float(np.mean([-lp for lp in logps]))

        # Sampled MAP DAG.
        map_nll, map_scored = scorer.nll_for_dag_on_row(
            sampled_map_dag,
            row_idx,
            score_manipulated_nodes=score_manipulated_nodes,
        )

        rows.append(
            {
                "row_idx": row_idx,
                "posterior_mixture_nll": mixture_nll,
                "posterior_mixture_nll_per_node": mixture_nll / scored_nodes,
                "posterior_expected_dag_nll": expected_nll,
                "posterior_expected_dag_nll_per_node": expected_nll / scored_nodes,
                "sampled_map_dag_nll": map_nll,
                "sampled_map_dag_nll_per_node": map_nll / map_scored,
                "num_scored_nodes": scored_nodes,
            }
        )

    per_row = pd.DataFrame(rows)

    summary_rows = []

    for method, col in [
        ("RWM posterior mixture", "posterior_mixture_nll_per_node"),
        ("RWM expected DAG", "posterior_expected_dag_nll_per_node"),
        ("RWM sampled MAP DAG", "sampled_map_dag_nll_per_node"),
    ]:
        vals = per_row[col].to_numpy(dtype=float)

        summary_rows.append(
            {
                "method": method,
                "mean_nll_per_node": float(vals.mean()),
                "se_nll_per_node": (
                    float(vals.std(ddof=1) / math.sqrt(len(vals)))
                    if len(vals) > 1 else 0.0
                ),
                "num_test_rows": int(len(vals)),
            }
        )

    summary = pd.DataFrame(summary_rows)

    return SachsPredictiveEvaluation(
        summary=summary,
        per_row=per_row,
        sampled_map_dag=list(sampled_map_dag),
        metadata={
            "num_posterior_dags": len(posterior_dags),
            "score_manipulated_nodes": score_manipulated_nodes,
        },
    )


def run_sachs_rwm_one_budget(
    *,
    data: SachsDiscreteData,
    cpdag_edges: Sequence[Edge],
    train_indices: Sequence[int],
    test_indices: Sequence[int],
    max_indegree: int,
    iss: float = 1.0,
    num_posterior_samples: int = 2_000,
    score_manipulated_nodes: bool = False,
) -> SachsPredictiveEvaluation:
    n = len(data.nodes)

    num_levels = [
        len(data.levels[node])
        for node in data.nodes
    ]

    candidate_parent_sets = possible_parent_sets_from_general_cpdag(
        n=n,
        cpdag_edges=cpdag_edges,
        max_indegree=max_indegree,
    )

    scorer = DiscreteInterventionalLocalScorer(
        x=data.x,
        intervention_targets=data.intervention_targets,
        candidate_parent_sets=candidate_parent_sets,
        num_levels=num_levels,
        iss=iss,
    )

    scorer.add_training_rows(train_indices)

    local_log_weights = scorer.copy_local_log_weights()

    posterior_dags = sample_weighted_dags(
        cpdag_edges=cpdag_edges,
        local_log_weights=local_log_weights,
        max_indegree=max_indegree,
        n=n,
        num_samples=num_posterior_samples,
        default_log_score=None,
    )

    sampled_map_dag = choose_sampled_map_dag(
        sampled_dags=posterior_dags,
        local_log_weights=local_log_weights,
        n=n,
    )

    return evaluate_sachs_posterior_predictive(
        scorer=scorer,
        test_indices=test_indices,
        posterior_dags=posterior_dags,
        sampled_map_dag=sampled_map_dag,
        score_manipulated_nodes=score_manipulated_nodes,
    )


# ---------------------------------------------------------------------
# Sachs RWM learning curve
# ---------------------------------------------------------------------


@dataclass
class SachsLearningCurveResult:
    fold_summary: pd.DataFrame
    aggregate_summary: pd.DataFrame
    per_row: pd.DataFrame
    metadata: Dict[str, Any]


def aggregate_sachs_learning_curve(
    fold_summary: pd.DataFrame,
) -> pd.DataFrame:
    """
    Aggregate over held-out target × subsampling replicate.

    This treats each held-out-target/repeat pair as the independent unit,
    rather than treating individual test rows as independent.
    """
    rows: List[Dict[str, Any]] = []

    group_cols = ["budget", "method"]

    for (budget, method), df in fold_summary.groupby(group_cols):
        vals = df["mean_nll_per_node"].to_numpy(dtype=float)

        rows.append(
            {
                "budget": int(budget),
                "method": method,
                "mean_nll_per_node": float(vals.mean()),
                "se_nll_per_node": (
                    float(vals.std(ddof=1) / math.sqrt(len(vals)))
                    if len(vals) > 1 else 0.0
                ),
                "num_folds": int(len(vals)),
            }
        )

    out = pd.DataFrame(rows)
    out = out.sort_values(["method", "budget"]).reset_index(drop=True)

    return out


def run_sachs_rwm_learning_curve(
    *,
    data: SachsDiscreteData,
    cpdag_edges: Sequence[Edge],
    budgets: Sequence[int],
    max_indegree: int,
    heldout_targets: Optional[Sequence[Any]] = None,
    budget_mode: str = "total",
    num_subsample_repeats: int = 5,
    random_seed: int = 0,
    iss: float = 1.0,
    num_posterior_samples: int = 2_000,
    score_manipulated_nodes: bool = False,
    include_empty_target_train: bool = True,
    show_progress: bool = True,
) -> SachsLearningCurveResult:
    """
    Leave-one-intervention-target-out Sachs learning curve.

    For each held-out target h:
        test set = all rows whose INT target is h.
        training pool = rows whose INT target is not h.

    For each repeat:
        choose nested training subsets at the requested budgets.

    For each budget:
        run RWM and evaluate held-out NLL on h.
    """
    heldout_targets_norm = _normalise_heldout_targets(data, heldout_targets)
    groups = _indices_by_target(data)

    tasks = []

    for heldout_target in heldout_targets_norm:
        heldout_target = canonical_parent_set(heldout_target)
        test_indices = groups.get(heldout_target, [])

        if len(test_indices) == 0:
            print(f"Skipping heldout target {_target_name(data, heldout_target)}: no rows.")
            continue

        for repeat in range(int(num_subsample_repeats)):
            tasks.append((heldout_target, repeat, test_indices))

    fold_summary_rows: List[pd.DataFrame] = []
    per_row_dfs: List[pd.DataFrame] = []

    iterator = tasks

    if show_progress:
        iterator = tqdm(tasks, desc="Sachs RWM learning curve")

    for heldout_target, repeat, test_indices in iterator:
        target_label = _target_name(data, heldout_target)

        if show_progress and hasattr(iterator, "set_postfix"):
            iterator.set_postfix({"heldout": target_label, "repeat": repeat})

        seed_seq = np.random.SeedSequence(
            [int(random_seed), int(repeat)] + [int(v) for v in heldout_target]
        )
        rng = np.random.default_rng(seed_seq)

        train_by_budget = _make_nested_training_indices_by_budget(
            data=data,
            heldout_target=heldout_target,
            budgets=budgets,
            rng=rng,
            budget_mode=budget_mode,
            include_empty_target_train=include_empty_target_train,
        )

        for budget in sorted(train_by_budget):
            train_indices = train_by_budget[budget]

            eval_result = run_sachs_rwm_one_budget(
                data=data,
                cpdag_edges=cpdag_edges,
                train_indices=train_indices,
                test_indices=test_indices,
                max_indegree=max_indegree,
                iss=iss,
                num_posterior_samples=num_posterior_samples,
                score_manipulated_nodes=score_manipulated_nodes,
            )

            fs = eval_result.summary.copy()
            fs.insert(0, "budget", int(budget))
            fs.insert(0, "actual_train_size", int(len(train_indices)))
            fs.insert(0, "repeat", int(repeat))
            fs.insert(0, "heldout_target", target_label)
            fs.insert(0, "heldout_target_tuple", str(tuple(heldout_target)))

            fold_summary_rows.append(fs)

            pr = eval_result.per_row.copy()
            pr.insert(0, "budget", int(budget))
            pr.insert(0, "actual_train_size", int(len(train_indices)))
            pr.insert(0, "repeat", int(repeat))
            pr.insert(0, "heldout_target", target_label)
            pr.insert(0, "heldout_target_tuple", str(tuple(heldout_target)))

            per_row_dfs.append(pr)

    if len(fold_summary_rows) == 0:
        raise RuntimeError("No Sachs folds were run.")

    fold_summary = pd.concat(fold_summary_rows, ignore_index=True, sort=False)
    per_row = pd.concat(per_row_dfs, ignore_index=True, sort=False)

    aggregate_summary = aggregate_sachs_learning_curve(fold_summary)

    return SachsLearningCurveResult(
        fold_summary=fold_summary,
        aggregate_summary=aggregate_summary,
        per_row=per_row,
        metadata={
            "budgets": list(int(b) for b in budgets),
            "budget_mode": budget_mode,
            "num_subsample_repeats": int(num_subsample_repeats),
            "random_seed": int(random_seed),
            "iss": float(iss),
            "num_posterior_samples": int(num_posterior_samples),
            "score_manipulated_nodes": bool(score_manipulated_nodes),
            "include_empty_target_train": bool(include_empty_target_train),
            "max_indegree": int(max_indegree),
            "heldout_targets": [
                _target_name(data, t)
                for t in heldout_targets_norm
            ],
        },
    )


# ---------------------------------------------------------------------
# Fixed-DAG point evaluation
# ---------------------------------------------------------------------


@dataclass
class SachsPointDagEvaluation:
    summary: pd.DataFrame
    per_row: pd.DataFrame
    dag_edges: List[Edge]
    metadata: Dict[str, Any]


def evaluate_sachs_point_dag(
    *,
    data: SachsDiscreteData,
    dag_edges: Sequence[Edge],
    train_indices: Sequence[int],
    test_indices: Sequence[int],
    method: str,
    iss: float = 1.0,
    score_manipulated_nodes: bool = False,
) -> SachsPointDagEvaluation:
    """
    Fit Dirichlet-smoothed discrete CPTs for a fixed DAG using the same
    intervention-aware convention as RWM, then evaluate held-out NLL.
    """
    n = len(data.nodes)

    num_levels = [
        len(data.levels[node])
        for node in data.nodes
    ]

    parents = parents_from_dag_edges(dag_edges, n)
    candidate_parent_sets = {
        v: [parents[v]]
        for v in range(n)
    }

    scorer = DiscreteInterventionalLocalScorer(
        x=data.x,
        intervention_targets=data.intervention_targets,
        candidate_parent_sets=candidate_parent_sets,
        num_levels=num_levels,
        iss=iss,
    )

    scorer.add_training_rows(train_indices)

    rows: List[Dict[str, Any]] = []

    for row_idx in test_indices:
        nll, scored = scorer.nll_for_dag_on_row(
            dag_edges,
            int(row_idx),
            score_manipulated_nodes=score_manipulated_nodes,
        )

        rows.append(
            {
                "row_idx": int(row_idx),
                "nll": float(nll),
                "nll_per_node": float(nll / scored),
                "num_scored_nodes": int(scored),
            }
        )

    per_row = pd.DataFrame(rows)

    vals = per_row["nll_per_node"].to_numpy(dtype=float)

    summary = pd.DataFrame(
        [
            {
                "method": method,
                "mean_nll_per_node": float(vals.mean()),
                "se_nll_per_node": (
                    float(vals.std(ddof=1) / math.sqrt(len(vals)))
                    if len(vals) > 1 else 0.0
                ),
                "num_test_rows": int(len(vals)),
                "num_edges": int(len(dag_edges)),
            }
        ]
    )

    return SachsPointDagEvaluation(
        summary=summary,
        per_row=per_row,
        dag_edges=list(dag_edges),
        metadata={
            "method": method,
            "iss": float(iss),
            "score_manipulated_nodes": bool(score_manipulated_nodes),
        },
    )


# ---------------------------------------------------------------------
# bnlearn hc/tabu + mbde baseline
# ---------------------------------------------------------------------


def _format_int_map_for_r(int_to_node: Dict[int, str]) -> str:
    return ",".join(
        f"{int(k)}:{v}"
        for k, v in sorted(int_to_node.items())
    )


def _write_bnlearn_mbde_r_script(script_path: Path) -> None:
    script_path = Path(script_path)

    script = r'''
suppressPackageStartupMessages(library(bnlearn))

parse_args <- function(args) {
  out <- list()
  for (arg in args) {
    if (grepl("^--", arg)) {
      parts <- strsplit(sub("^--", "", arg), "=", fixed = FALSE)[[1]]
      key <- parts[1]
      value <- paste(parts[-1], collapse = "=")
      out[[key]] <- value
    }
  }
  out
}

get_arg <- function(args, key, default = NULL) {
  if (!is.null(args[[key]])) {
    args[[key]]
  } else {
    default
  }
}

parse_int_map <- function(s) {
  out <- list()

  if (is.null(s) || nchar(s) == 0) {
    return(out)
  }

  pieces <- strsplit(s, ",", fixed = TRUE)[[1]]

  for (piece in pieces) {
    kv <- strsplit(piece, ":", fixed = TRUE)[[1]]

    if (length(kv) != 2) {
      stop(paste("Bad int_map entry:", piece))
    }

    out[[kv[1]]] <- kv[2]
  }

  out
}

args <- parse_args(commandArgs(trailingOnly = TRUE))

train_csv <- get_arg(args, "train_csv")
arcs_csv <- get_arg(args, "arcs_csv")
meta_csv <- get_arg(args, "meta_csv", "")
nodes_arg <- get_arg(args, "nodes")
int_map_arg <- get_arg(args, "int_map")

iss <- as.numeric(get_arg(args, "iss", "1"))
tabu_len <- as.integer(get_arg(args, "tabu", "50"))
maxp <- as.integer(get_arg(args, "maxp", "3"))
seed <- as.integer(get_arg(args, "seed", "1"))
algorithm <- get_arg(args, "algorithm", "hc")

if (is.null(train_csv) || is.null(arcs_csv) || is.null(nodes_arg)) {
  stop("Required arguments: --train_csv=..., --arcs_csv=..., --nodes=...")
}

nodes <- strsplit(nodes_arg, ",", fixed = TRUE)[[1]]
int_map <- parse_int_map(int_map_arg)

train_df <- read.csv(train_csv, stringsAsFactors = FALSE, check.names = FALSE)

missing_nodes <- setdiff(nodes, names(train_df))
if (length(missing_nodes) > 0) {
  stop(paste("Training CSV is missing nodes:", paste(missing_nodes, collapse = ",")))
}

if (!("INT" %in% names(train_df))) {
  stop("Training CSV must contain an INT column.")
}

if (nrow(train_df) == 0) {
  stop("Training CSV has zero rows.")
}

# Sachs variables are three-level discretisations in the bnlearn file.
# Using fixed levels keeps factors consistent across budgets and folds.
for (node in nodes) {
  train_df[[node]] <- factor(train_df[[node]], levels = c(1, 2, 3))
}

train_df$INT <- as.integer(train_df$INT)

EXP_FULL <- vector("list", length(nodes))
names(EXP_FULL) <- nodes

for (node in nodes) {
  EXP_FULL[[node]] <- integer(0)
}

for (code in names(int_map)) {
  node <- int_map[[code]]

  if (node %in% nodes) {
    EXP_FULL[[node]] <- which(train_df$INT == as.integer(code))
  }
}

exp_counts <- sapply(EXP_FULL, length)

# Critical: pass only nonempty entries to bnlearn.
EXP <- EXP_FULL[exp_counts > 0]

num_exp_rows <- length(unique(unlist(EXP, use.names = FALSE)))

if (!is.null(meta_csv) && nchar(meta_csv) > 0) {
  diag_csv <- sub("\\.csv$", "_diagnostics.csv", meta_csv)

  diag_df <- data.frame(
    node = names(exp_counts),
    num_exp_rows = as.integer(exp_counts)
  )

  write.csv(diag_df, diag_csv, row.names = FALSE)
}

message("num_train_rows = ", nrow(train_df))
message("num_exp_rows = ", num_exp_rows)
message("num_active_exp_nodes = ", length(EXP))
message("algorithm = ", algorithm)
message("score candidate = ", ifelse(num_exp_rows > 0, "mbde", "bde"))
message("exp counts:")
print(data.frame(node = names(exp_counts), num_exp_rows = as.integer(exp_counts)))

set.seed(seed)

if (num_exp_rows > 0 && length(EXP) > 0) {
  score_used <- "mbde"

  if (algorithm == "tabu") {
    fit <- tabu(
      train_df[, nodes, drop = FALSE],
      score = "mbde",
      exp = EXP,
      iss = iss,
      tabu = tabu_len,
      maxp = maxp,
      optimized = FALSE,
      debug = FALSE
    )
  } else if (algorithm == "hc") {
    fit <- hc(
      train_df[, nodes, drop = FALSE],
      score = "mbde",
      exp = EXP,
      iss = iss,
      maxp = maxp,
      optimized = FALSE,
      debug = FALSE
    )
  } else {
    stop(paste("Unknown algorithm:", algorithm))
  }

} else {
  score_used <- "bde"

  if (algorithm == "tabu") {
    fit <- tabu(
      train_df[, nodes, drop = FALSE],
      score = "bde",
      iss = iss,
      tabu = tabu_len,
      maxp = maxp,
      optimized = FALSE,
      debug = FALSE
    )
  } else if (algorithm == "hc") {
    fit <- hc(
      train_df[, nodes, drop = FALSE],
      score = "bde",
      iss = iss,
      maxp = maxp,
      optimized = FALSE,
      debug = FALSE
    )
  } else {
    stop(paste("Unknown algorithm:", algorithm))
  }
}

a <- arcs(fit)

if (is.null(a) || length(a) == 0) {
  a_df <- data.frame(from = character(0), to = character(0))
} else {
  a_df <- as.data.frame(a, stringsAsFactors = FALSE)
  names(a_df) <- c("from", "to")
}

write.csv(a_df, arcs_csv, row.names = FALSE)

if (!is.null(meta_csv) && nchar(meta_csv) > 0) {
  meta_df <- data.frame(
    num_train_rows = nrow(train_df),
    num_experimental_rows = num_exp_rows,
    num_active_exp_nodes = length(EXP),
    score_used = score_used,
    algorithm = algorithm,
    num_arcs = nrow(a_df),
    iss = iss,
    tabu = tabu_len,
    maxp = maxp,
    seed = seed
  )

  write.csv(meta_df, meta_csv, row.names = FALSE)

  exp_counts_df <- data.frame(
    node = names(exp_counts),
    num_exp_rows = as.integer(exp_counts)
  )

  write.csv(
    exp_counts_df,
    sub("\\.csv$", "_exp_counts.csv", meta_csv),
    row.names = FALSE
  )
}
'''

    script_path.write_text(script)


def _bnlearn_arcs_to_edges(
    arcs_df: pd.DataFrame,
    data: SachsDiscreteData,
) -> List[Edge]:
    if arcs_df is None or len(arcs_df) == 0:
        return []

    edges: List[Edge] = []

    for _, row in arcs_df.iterrows():
        u_name = str(row["from"])
        v_name = str(row["to"])

        if u_name not in data.node_to_idx:
            raise ValueError(f"Unknown bnlearn source node: {u_name}")

        if v_name not in data.node_to_idx:
            raise ValueError(f"Unknown bnlearn target node: {v_name}")

        edges.append((data.node_to_idx[u_name], data.node_to_idx[v_name]))

    return sorted(set(edges))


def run_bnlearn_mbde_arcs(
    *,
    data: SachsDiscreteData,
    train_indices: Sequence[int],
    max_indegree: int,
    iss: float = 1.0,
    tabu: int = 50,
    seed: int = 1,
    int_to_node: Optional[Dict[int, str]] = None,
    rscript_executable: str = "Rscript",
    work_dir: Optional[str | Path] = None,
    algorithm: str = "hc",
) -> Tuple[List[Edge], pd.DataFrame, pd.DataFrame]:
    """
    Run bnlearn::hc or bnlearn::tabu with intervention-aware mbde
    where possible, falling back to BDe when there are no experimental
    observations in the training set.

    Returns learned arcs as integer-indexed DAG edges.
    """
    if algorithm not in {"hc", "tabu"}:
        raise ValueError("algorithm must be 'hc' or 'tabu'.")

    if int_to_node is None:
        int_to_node = default_sachs_int_to_node(data.nodes)

    if work_dir is None:
        tmp_context = tempfile.TemporaryDirectory()
        tmp_dir = Path(tmp_context.name)
    else:
        tmp_context = None
        tmp_dir = Path(work_dir)
        tmp_dir.mkdir(parents=True, exist_ok=True)

    try:
        script_path = tmp_dir / "run_bnlearn_mbde.R"
        train_csv = tmp_dir / "train.csv"
        arcs_csv = tmp_dir / "arcs.csv"
        meta_csv = tmp_dir / "meta.csv"

        _write_bnlearn_mbde_r_script(script_path)

        train_df = data.raw.iloc[list(train_indices)][list(data.nodes) + ["INT"]].copy()
        train_df.to_csv(train_csv, index=False)

        cmd = [
            rscript_executable,
            str(script_path),
            f"--train_csv={train_csv}",
            f"--arcs_csv={arcs_csv}",
            f"--meta_csv={meta_csv}",
            f"--nodes={','.join(data.nodes)}",
            f"--int_map={_format_int_map_for_r(int_to_node)}",
            f"--iss={float(iss)}",
            f"--tabu={int(tabu)}",
            f"--maxp={int(max_indegree)}",
            f"--seed={int(seed)}",
            f"--algorithm={algorithm}",
        ]

        completed = subprocess.run(
            cmd,
            check=True,
            capture_output=True,
            text=True,
        )

        arcs_df = pd.read_csv(arcs_csv)
        meta_df = pd.read_csv(meta_csv) if meta_csv.exists() else pd.DataFrame()

        dag_edges = _bnlearn_arcs_to_edges(arcs_df, data)

        if tmp_context is None:
            (tmp_dir / "stdout.txt").write_text(completed.stdout or "")
            (tmp_dir / "stderr.txt").write_text(completed.stderr or "")

        return dag_edges, arcs_df, meta_df

    except subprocess.CalledProcessError as e:
        print("bnlearn R command failed.")
        print("STDOUT:")
        print(e.stdout)
        print("STDERR:")
        print(e.stderr)
        raise

    finally:
        if tmp_context is not None:
            tmp_context.cleanup()


# Backwards-compatible alias.
run_bnlearn_tabu_mbde_arcs = run_bnlearn_mbde_arcs


def run_sachs_bnlearn_mbde_one_budget(
    *,
    data: SachsDiscreteData,
    train_indices: Sequence[int],
    test_indices: Sequence[int],
    max_indegree: int,
    iss: float = 1.0,
    tabu: int = 50,
    seed: int = 1,
    score_manipulated_nodes: bool = False,
    int_to_node: Optional[Dict[int, str]] = None,
    rscript_executable: str = "Rscript",
    work_dir: Optional[str | Path] = None,
    algorithm: str = "hc",
    method_name: Optional[str] = None,
) -> SachsPointDagEvaluation:
    if method_name is None:
        method_name = f"bnlearn {algorithm} + mbde"

    dag_edges, arcs_df, meta_df = run_bnlearn_mbde_arcs(
        data=data,
        train_indices=train_indices,
        max_indegree=max_indegree,
        iss=iss,
        tabu=tabu,
        seed=seed,
        int_to_node=int_to_node,
        rscript_executable=rscript_executable,
        work_dir=work_dir,
        algorithm=algorithm,
    )

    evaluation = evaluate_sachs_point_dag(
        data=data,
        dag_edges=dag_edges,
        train_indices=train_indices,
        test_indices=test_indices,
        method=method_name,
        iss=iss,
        score_manipulated_nodes=score_manipulated_nodes,
    )

    evaluation.metadata.update(
        {
            "bnlearn_arcs": arcs_df,
            "bnlearn_meta": meta_df,
            "tabu": int(tabu),
            "max_indegree": int(max_indegree),
            "seed": int(seed),
            "algorithm": algorithm,
        }
    )

    return evaluation


# Backwards-compatible alias.
run_sachs_bnlearn_tabu_mbde_one_budget = run_sachs_bnlearn_mbde_one_budget


# ---------------------------------------------------------------------
# bnlearn hc/tabu + mbde learning curve
# ---------------------------------------------------------------------


@dataclass
class SachsBnlearnLearningCurveResult:
    fold_summary: pd.DataFrame
    aggregate_summary: pd.DataFrame
    per_row: pd.DataFrame
    metadata: Dict[str, Any]


def run_sachs_bnlearn_mbde_learning_curve(
    *,
    data: SachsDiscreteData,
    budgets: Sequence[int],
    max_indegree: int,
    heldout_targets: Optional[Sequence[Any]] = None,
    budget_mode: str = "total",
    num_subsample_repeats: int = 5,
    random_seed: int = 0,
    iss: float = 1.0,
    tabu: int = 50,
    score_manipulated_nodes: bool = False,
    include_empty_target_train: bool = True,
    int_to_node: Optional[Dict[int, str]] = None,
    rscript_executable: str = "Rscript",
    work_dir: str | Path = "results/sachs_bnlearn_tmp",
    show_progress: bool = True,
    algorithm: str = "hc",
) -> SachsBnlearnLearningCurveResult:
    """
    Leave-one-intervention-target-out learning curve for bnlearn hc/tabu + mbde.

    Use algorithm="hc" for the main Sachs learning curve. The code still
    supports algorithm="tabu", but tabu+mbde may crash in some Windows/R builds.
    """
    if algorithm not in {"hc", "tabu"}:
        raise ValueError("algorithm must be 'hc' or 'tabu'.")

    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    heldout_targets_norm = _normalise_heldout_targets(data, heldout_targets)
    groups = _indices_by_target(data)

    tasks = []

    for heldout_target in heldout_targets_norm:
        heldout_target = canonical_parent_set(heldout_target)
        test_indices = groups.get(heldout_target, [])

        if len(test_indices) == 0:
            print(f"Skipping heldout target {_target_name(data, heldout_target)}: no rows.")
            continue

        for repeat in range(int(num_subsample_repeats)):
            tasks.append((heldout_target, repeat, test_indices))

    fold_summary_rows: List[pd.DataFrame] = []
    per_row_dfs: List[pd.DataFrame] = []

    iterator = tasks

    if show_progress:
        iterator = tqdm(tasks, desc=f"Sachs bnlearn {algorithm}+mbde")

    method_name = f"bnlearn {algorithm} + mbde"

    for heldout_target, repeat, test_indices in iterator:
        target_label = _target_name(data, heldout_target)

        if show_progress and hasattr(iterator, "set_postfix"):
            iterator.set_postfix({"heldout": target_label, "repeat": repeat})

        seed_seq = np.random.SeedSequence(
            [int(random_seed), int(repeat)] + [int(v) for v in heldout_target]
        )
        rng = np.random.default_rng(seed_seq)

        train_by_budget = _make_nested_training_indices_by_budget(
            data=data,
            heldout_target=heldout_target,
            budgets=budgets,
            rng=rng,
            budget_mode=budget_mode,
            include_empty_target_train=include_empty_target_train,
        )

        for budget in sorted(train_by_budget):
            train_indices = train_by_budget[budget]

            safe_target_label = target_label.replace("+", "_").replace("/", "_")
            fold_work_dir = (
                work_dir
                / f"heldout_{safe_target_label}"
                / f"repeat_{int(repeat)}"
                / f"budget_{int(budget)}"
            )
            fold_work_dir.mkdir(parents=True, exist_ok=True)

            eval_result = run_sachs_bnlearn_mbde_one_budget(
                data=data,
                train_indices=train_indices,
                test_indices=test_indices,
                max_indegree=max_indegree,
                iss=iss,
                tabu=tabu,
                seed=int(random_seed + 1009 * repeat + 9176 * int(budget)),
                score_manipulated_nodes=score_manipulated_nodes,
                int_to_node=int_to_node,
                rscript_executable=rscript_executable,
                work_dir=fold_work_dir,
                algorithm=algorithm,
                method_name=method_name,
            )

            fs = eval_result.summary.copy()
            fs.insert(0, "budget", int(budget))
            fs.insert(0, "actual_train_size", int(len(train_indices)))
            fs.insert(0, "repeat", int(repeat))
            fs.insert(0, "heldout_target", target_label)
            fs.insert(0, "heldout_target_tuple", str(tuple(heldout_target)))

            fold_summary_rows.append(fs)

            pr = eval_result.per_row.copy()
            pr.insert(0, "budget", int(budget))
            pr.insert(0, "actual_train_size", int(len(train_indices)))
            pr.insert(0, "repeat", int(repeat))
            pr.insert(0, "heldout_target", target_label)
            pr.insert(0, "heldout_target_tuple", str(tuple(heldout_target)))
            pr.insert(0, "method", method_name)

            per_row_dfs.append(pr)

    if len(fold_summary_rows) == 0:
        raise RuntimeError("No Sachs bnlearn folds were run.")

    fold_summary = pd.concat(fold_summary_rows, ignore_index=True, sort=False)
    per_row = pd.concat(per_row_dfs, ignore_index=True, sort=False)

    aggregate_summary = aggregate_sachs_learning_curve(fold_summary)

    return SachsBnlearnLearningCurveResult(
        fold_summary=fold_summary,
        aggregate_summary=aggregate_summary,
        per_row=per_row,
        metadata={
            "budgets": list(int(b) for b in budgets),
            "budget_mode": budget_mode,
            "num_subsample_repeats": int(num_subsample_repeats),
            "random_seed": int(random_seed),
            "iss": float(iss),
            "tabu": int(tabu),
            "algorithm": algorithm,
            "score_manipulated_nodes": bool(score_manipulated_nodes),
            "include_empty_target_train": bool(include_empty_target_train),
            "max_indegree": int(max_indegree),
            "heldout_targets": [
                _target_name(data, t)
                for t in heldout_targets_norm
            ],
        },
    )


# Backwards-compatible alias.
run_sachs_bnlearn_tabu_mbde_learning_curve = run_sachs_bnlearn_mbde_learning_curve


# ---------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------


def plot_sachs_learning_curve(
    aggregate_summary: pd.DataFrame,
    *,
    methods: Optional[Sequence[str]] = None,
    title: str = "Sachs held-out perturbation prediction",
    ylabel: str = "Held-out NLL per scored node",
):
    import matplotlib.pyplot as plt

    df = aggregate_summary.copy()

    if methods is not None:
        df = df[df["method"].isin(methods)].copy()

    plt.figure(figsize=(7.5, 4.5))

    for method, g in df.groupby("method"):
        g = g.sort_values("budget")

        x = g["budget"].to_numpy(dtype=float)
        y = g["mean_nll_per_node"].to_numpy(dtype=float)
        se = g["se_nll_per_node"].to_numpy(dtype=float)

        plt.plot(x, y, marker="o", label=method)
        plt.fill_between(x, y - se, y + se, alpha=0.15)

    plt.xlabel("Interventional training samples")
    plt.ylabel(ylabel)
    plt.title(title)
    plt.legend()
    plt.tight_layout()
    plt.show()


# ---------------------------------------------------------------------
# Seen-intervention Sachs learning curves
# ---------------------------------------------------------------------


def _make_seen_intervention_train_test_by_budget(
    *,
    data: SachsDiscreteData,
    test_target: ParentSet,
    budgets: Sequence[int],
    rng: np.random.Generator,
    budget_mode: str = "per_target",
    include_empty_target_train: bool = True,
    test_fraction: float = 0.5,
    num_test_per_target: Optional[int] = None,
    min_test_rows: int = 1,
) -> Tuple[Dict[int, List[int]], List[int], Dict[str, Any]]:
    """
    Build nested training sets and a fixed test set for one intervention target.

    Unlike the leave-one-target-out split, this split does NOT test on an
    unseen intervention target.

    For a focal target h:
        - randomly reserve some h-rows as the fixed test set;
        - the remaining h-rows are available for training;
        - rows from all other intervention targets are also available for training;
        - at budget b, use up to b rows per intervention target.

    Currently this function is intentionally restricted to
    budget_mode="per_target", because that guarantees that positive budgets
    include training rows from the same intervention target being tested.
    """
    if budget_mode != "per_target":
        raise ValueError(
            "Seen-intervention Sachs curves currently require "
            "budget_mode='per_target'."
        )

    test_target = canonical_parent_set(test_target)
    budgets = sorted(int(b) for b in budgets)

    groups = _indices_by_target(data)

    if test_target not in groups or len(groups[test_target]) == 0:
        raise ValueError(
            f"No rows available for test target {_target_name(data, test_target)}."
        )

    nonempty_targets = sorted(
        [t for t in groups if len(t) > 0],
        key=lambda t: (len(t), t),
    )

    target_rows = list(groups[test_target])
    rng.shuffle(target_rows)

    if len(target_rows) < 2:
        raise ValueError(
            f"Need at least two rows for target {_target_name(data, test_target)} "
            "to create a train/test split."
        )

    if num_test_per_target is None:
        n_test = int(round(float(test_fraction) * len(target_rows)))
    else:
        n_test = int(num_test_per_target)

    n_test = max(int(min_test_rows), n_test)
    n_test = min(n_test, len(target_rows) - 1)

    test_indices = sorted(int(i) for i in target_rows[:n_test])
    focal_train_pool = list(target_rows[n_test:])

    train_pool_by_target: Dict[ParentSet, List[int]] = {}

    for target in nonempty_targets:
        if target == test_target:
            train_pool_by_target[target] = list(focal_train_pool)
        else:
            rows = list(groups[target])
            rng.shuffle(rows)
            train_pool_by_target[target] = rows

    empty_rows = list(groups.get((), []))

    train_by_budget: Dict[int, List[int]] = {}

    for budget in budgets:
        chosen: List[int] = []

        for target in nonempty_targets:
            pool = train_pool_by_target[target]
            chosen.extend(pool[: min(int(budget), len(pool))])

        if include_empty_target_train:
            train_indices = list(empty_rows) + list(chosen)
        else:
            train_indices = list(chosen)

        # Defensive: ensure no overlap with the focal test set.
        train_set = set(int(i) for i in train_indices)
        test_set = set(int(i) for i in test_indices)

        overlap = train_set.intersection(test_set)

        if overlap:
            raise RuntimeError(
                f"Train/test overlap for target {_target_name(data, test_target)}: "
                f"{sorted(overlap)[:10]}"
            )

        train_by_budget[int(budget)] = sorted(train_set)

    metadata = {
        "test_target": _target_name(data, test_target),
        "test_target_tuple": tuple(test_target),
        "num_test_rows": int(len(test_indices)),
        "num_available_focal_train_rows": int(len(focal_train_pool)),
        "num_intervention_targets": int(len(nonempty_targets)),
        "budget_mode": budget_mode,
        "test_fraction": float(test_fraction),
        "num_test_per_target": (
            None if num_test_per_target is None else int(num_test_per_target)
        ),
        "include_empty_target_train": bool(include_empty_target_train),
    }

    return train_by_budget, test_indices, metadata


def run_sachs_rwm_seen_intervention_learning_curve(
    *,
    data: SachsDiscreteData,
    cpdag_edges: Sequence[Edge],
    budgets: Sequence[int],
    max_indegree: int,
    targets: Optional[Sequence[Any]] = None,
    budget_mode: str = "per_target",
    num_subsample_repeats: int = 5,
    random_seed: int = 0,
    iss: float = 1.0,
    num_posterior_samples: int = 2_000,
    score_manipulated_nodes: bool = False,
    include_empty_target_train: bool = True,
    test_fraction: float = 0.5,
    num_test_per_target: Optional[int] = None,
    show_progress: bool = True,
) -> SachsLearningCurveResult:
    """
    Sachs RWM curve where the test intervention target is seen during training.

    For each target h:
        - reserve a fixed subset of h-rows for testing;
        - use the remaining h-rows as part of the training pool;
        - at positive budget b, include up to b h-rows in training.
    """
    targets_norm = _normalise_heldout_targets(data, targets)
    groups = _indices_by_target(data)

    tasks = []

    for target in targets_norm:
        target = canonical_parent_set(target)
        test_rows = groups.get(target, [])

        if len(test_rows) == 0:
            print(f"Skipping target {_target_name(data, target)}: no rows.")
            continue

        for repeat in range(int(num_subsample_repeats)):
            tasks.append((target, repeat))

    fold_summary_rows: List[pd.DataFrame] = []
    per_row_dfs: List[pd.DataFrame] = []

    iterator = tasks

    if show_progress:
        iterator = tqdm(tasks, desc="Sachs RWM seen-intervention curve")

    for target, repeat in iterator:
        target_label = _target_name(data, target)

        if show_progress and hasattr(iterator, "set_postfix"):
            iterator.set_postfix({"target": target_label, "repeat": repeat})

        seed_seq = np.random.SeedSequence(
            [int(random_seed), int(repeat)] + [int(v) for v in target]
        )
        rng = np.random.default_rng(seed_seq)

        train_by_budget, test_indices, split_meta = (
            _make_seen_intervention_train_test_by_budget(
                data=data,
                test_target=target,
                budgets=budgets,
                rng=rng,
                budget_mode=budget_mode,
                include_empty_target_train=include_empty_target_train,
                test_fraction=test_fraction,
                num_test_per_target=num_test_per_target,
            )
        )

        target_rows_set = set(groups[target])

        for budget in sorted(train_by_budget):
            train_indices = train_by_budget[budget]

            focal_train_size = sum(
                int(i) in target_rows_set
                for i in train_indices
            )

            eval_result = run_sachs_rwm_one_budget(
                data=data,
                cpdag_edges=cpdag_edges,
                train_indices=train_indices,
                test_indices=test_indices,
                max_indegree=max_indegree,
                iss=iss,
                num_posterior_samples=num_posterior_samples,
                score_manipulated_nodes=score_manipulated_nodes,
            )

            fs = eval_result.summary.copy()
            fs.insert(0, "budget", int(budget))
            fs.insert(0, "actual_train_size", int(len(train_indices)))
            fs.insert(0, "focal_target_train_size", int(focal_train_size))
            fs.insert(0, "num_test_rows_for_target", int(len(test_indices)))
            fs.insert(0, "repeat", int(repeat))
            fs.insert(0, "test_target", target_label)
            fs.insert(0, "test_target_tuple", str(tuple(target)))

            fold_summary_rows.append(fs)

            pr = eval_result.per_row.copy()
            pr.insert(0, "budget", int(budget))
            pr.insert(0, "actual_train_size", int(len(train_indices)))
            pr.insert(0, "focal_target_train_size", int(focal_train_size))
            pr.insert(0, "num_test_rows_for_target", int(len(test_indices)))
            pr.insert(0, "repeat", int(repeat))
            pr.insert(0, "test_target", target_label)
            pr.insert(0, "test_target_tuple", str(tuple(target)))

            per_row_dfs.append(pr)

    if len(fold_summary_rows) == 0:
        raise RuntimeError("No Sachs seen-intervention RWM folds were run.")

    fold_summary = pd.concat(fold_summary_rows, ignore_index=True, sort=False)
    per_row = pd.concat(per_row_dfs, ignore_index=True, sort=False)

    aggregate_summary = aggregate_sachs_learning_curve(fold_summary)

    return SachsLearningCurveResult(
        fold_summary=fold_summary,
        aggregate_summary=aggregate_summary,
        per_row=per_row,
        metadata={
            "split": "seen_intervention",
            "budgets": list(int(b) for b in budgets),
            "budget_mode": budget_mode,
            "num_subsample_repeats": int(num_subsample_repeats),
            "random_seed": int(random_seed),
            "iss": float(iss),
            "num_posterior_samples": int(num_posterior_samples),
            "score_manipulated_nodes": bool(score_manipulated_nodes),
            "include_empty_target_train": bool(include_empty_target_train),
            "test_fraction": float(test_fraction),
            "num_test_per_target": (
                None if num_test_per_target is None else int(num_test_per_target)
            ),
            "max_indegree": int(max_indegree),
            "targets": [
                _target_name(data, t)
                for t in targets_norm
            ],
        },
    )


def run_sachs_bnlearn_mbde_seen_intervention_learning_curve(
    *,
    data: SachsDiscreteData,
    budgets: Sequence[int],
    max_indegree: int,
    targets: Optional[Sequence[Any]] = None,
    budget_mode: str = "per_target",
    num_subsample_repeats: int = 5,
    random_seed: int = 0,
    iss: float = 1.0,
    tabu: int = 50,
    score_manipulated_nodes: bool = False,
    include_empty_target_train: bool = True,
    int_to_node: Optional[Dict[int, str]] = None,
    rscript_executable: str = "Rscript",
    work_dir: str | Path = "results/sachs_bnlearn_seen_intervention",
    show_progress: bool = True,
    algorithm: str = "hc",
    test_fraction: float = 0.5,
    num_test_per_target: Optional[int] = None,
) -> SachsBnlearnLearningCurveResult:
    """
    Sachs bnlearn hc/tabu + mbde curve where the test intervention target
    is seen during training.
    """
    if algorithm not in {"hc", "tabu"}:
        raise ValueError("algorithm must be 'hc' or 'tabu'.")

    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    targets_norm = _normalise_heldout_targets(data, targets)
    groups = _indices_by_target(data)

    tasks = []

    for target in targets_norm:
        target = canonical_parent_set(target)
        test_rows = groups.get(target, [])

        if len(test_rows) == 0:
            print(f"Skipping target {_target_name(data, target)}: no rows.")
            continue

        for repeat in range(int(num_subsample_repeats)):
            tasks.append((target, repeat))

    fold_summary_rows: List[pd.DataFrame] = []
    per_row_dfs: List[pd.DataFrame] = []

    iterator = tasks

    if show_progress:
        iterator = tqdm(tasks, desc=f"Sachs bnlearn {algorithm}+mbde seen-intervention")

    method_name = f"bnlearn {algorithm} + mbde"

    for target, repeat in iterator:
        target_label = _target_name(data, target)

        if show_progress and hasattr(iterator, "set_postfix"):
            iterator.set_postfix({"target": target_label, "repeat": repeat})

        seed_seq = np.random.SeedSequence(
            [int(random_seed), int(repeat)] + [int(v) for v in target]
        )
        rng = np.random.default_rng(seed_seq)

        train_by_budget, test_indices, split_meta = (
            _make_seen_intervention_train_test_by_budget(
                data=data,
                test_target=target,
                budgets=budgets,
                rng=rng,
                budget_mode=budget_mode,
                include_empty_target_train=include_empty_target_train,
                test_fraction=test_fraction,
                num_test_per_target=num_test_per_target,
            )
        )

        target_rows_set = set(groups[target])

        for budget in sorted(train_by_budget):
            train_indices = train_by_budget[budget]

            focal_train_size = sum(
                int(i) in target_rows_set
                for i in train_indices
            )

            safe_target_label = target_label.replace("+", "_").replace("/", "_")
            fold_work_dir = (
                work_dir
                / f"target_{safe_target_label}"
                / f"repeat_{int(repeat)}"
                / f"budget_{int(budget)}"
            )
            fold_work_dir.mkdir(parents=True, exist_ok=True)

            eval_result = run_sachs_bnlearn_mbde_one_budget(
                data=data,
                train_indices=train_indices,
                test_indices=test_indices,
                max_indegree=max_indegree,
                iss=iss,
                tabu=tabu,
                seed=int(random_seed + 1009 * repeat + 9176 * int(budget)),
                score_manipulated_nodes=score_manipulated_nodes,
                int_to_node=int_to_node,
                rscript_executable=rscript_executable,
                work_dir=fold_work_dir,
                algorithm=algorithm,
                method_name=method_name,
            )

            fs = eval_result.summary.copy()
            fs.insert(0, "budget", int(budget))
            fs.insert(0, "actual_train_size", int(len(train_indices)))
            fs.insert(0, "focal_target_train_size", int(focal_train_size))
            fs.insert(0, "num_test_rows_for_target", int(len(test_indices)))
            fs.insert(0, "repeat", int(repeat))
            fs.insert(0, "test_target", target_label)
            fs.insert(0, "test_target_tuple", str(tuple(target)))

            fold_summary_rows.append(fs)

            pr = eval_result.per_row.copy()
            pr.insert(0, "budget", int(budget))
            pr.insert(0, "actual_train_size", int(len(train_indices)))
            pr.insert(0, "focal_target_train_size", int(focal_train_size))
            pr.insert(0, "num_test_rows_for_target", int(len(test_indices)))
            pr.insert(0, "repeat", int(repeat))
            pr.insert(0, "test_target", target_label)
            pr.insert(0, "test_target_tuple", str(tuple(target)))
            pr.insert(0, "method", method_name)

            per_row_dfs.append(pr)

    if len(fold_summary_rows) == 0:
        raise RuntimeError("No Sachs seen-intervention bnlearn folds were run.")

    fold_summary = pd.concat(fold_summary_rows, ignore_index=True, sort=False)
    per_row = pd.concat(per_row_dfs, ignore_index=True, sort=False)

    aggregate_summary = aggregate_sachs_learning_curve(fold_summary)

    return SachsBnlearnLearningCurveResult(
        fold_summary=fold_summary,
        aggregate_summary=aggregate_summary,
        per_row=per_row,
        metadata={
            "split": "seen_intervention",
            "budgets": list(int(b) for b in budgets),
            "budget_mode": budget_mode,
            "num_subsample_repeats": int(num_subsample_repeats),
            "random_seed": int(random_seed),
            "iss": float(iss),
            "tabu": int(tabu),
            "algorithm": algorithm,
            "score_manipulated_nodes": bool(score_manipulated_nodes),
            "include_empty_target_train": bool(include_empty_target_train),
            "test_fraction": float(test_fraction),
            "num_test_per_target": (
                None if num_test_per_target is None else int(num_test_per_target)
            ),
            "max_indegree": int(max_indegree),
            "targets": [
                _target_name(data, t)
                for t in targets_norm
            ],
        },
    )


# Backwards-compatible naming option.
run_sachs_bnlearn_seen_intervention_learning_curve = (
    run_sachs_bnlearn_mbde_seen_intervention_learning_curve
)


# ---------------------------------------------------------------------
# Seen-intervention Sachs learning curves
# ---------------------------------------------------------------------


def _make_seen_intervention_train_test_by_budget(
    *,
    data: SachsDiscreteData,
    test_target: ParentSet,
    budgets: Sequence[int],
    rng: np.random.Generator,
    budget_mode: str = "per_target",
    include_empty_target_train: bool = True,
    test_fraction: float = 0.5,
    num_test_per_target: Optional[int] = None,
    min_test_rows: int = 1,
) -> Tuple[Dict[int, List[int]], List[int], Dict[str, Any]]:
    """
    Build nested training sets and a fixed test set for one intervention target.

    Unlike the leave-one-target-out split, this split does NOT test on an
    unseen intervention target.

    For a focal target h:
        - randomly reserve some h-rows as the fixed test set;
        - the remaining h-rows are available for training;
        - rows from all other intervention targets are also available for training;
        - at budget b, use up to b rows per intervention target.

    Currently this function is intentionally restricted to
    budget_mode="per_target", because that guarantees that positive budgets
    include training rows from the same intervention target being tested.
    """
    if budget_mode != "per_target":
        raise ValueError(
            "Seen-intervention Sachs curves currently require "
            "budget_mode='per_target'."
        )

    test_target = canonical_parent_set(test_target)
    budgets = sorted(int(b) for b in budgets)

    groups = _indices_by_target(data)

    if test_target not in groups or len(groups[test_target]) == 0:
        raise ValueError(
            f"No rows available for test target {_target_name(data, test_target)}."
        )

    nonempty_targets = sorted(
        [t for t in groups if len(t) > 0],
        key=lambda t: (len(t), t),
    )

    target_rows = list(groups[test_target])
    rng.shuffle(target_rows)

    if len(target_rows) < 2:
        raise ValueError(
            f"Need at least two rows for target {_target_name(data, test_target)} "
            "to create a train/test split."
        )

    if num_test_per_target is None:
        n_test = int(round(float(test_fraction) * len(target_rows)))
    else:
        n_test = int(num_test_per_target)

    n_test = max(int(min_test_rows), n_test)
    n_test = min(n_test, len(target_rows) - 1)

    test_indices = sorted(int(i) for i in target_rows[:n_test])
    focal_train_pool = list(target_rows[n_test:])

    train_pool_by_target: Dict[ParentSet, List[int]] = {}

    for target in nonempty_targets:
        if target == test_target:
            train_pool_by_target[target] = list(focal_train_pool)
        else:
            rows = list(groups[target])
            rng.shuffle(rows)
            train_pool_by_target[target] = rows

    empty_rows = list(groups.get((), []))

    train_by_budget: Dict[int, List[int]] = {}

    for budget in budgets:
        chosen: List[int] = []

        for target in nonempty_targets:
            pool = train_pool_by_target[target]
            chosen.extend(pool[: min(int(budget), len(pool))])

        if include_empty_target_train:
            train_indices = list(empty_rows) + list(chosen)
        else:
            train_indices = list(chosen)

        # Defensive: ensure no overlap with the focal test set.
        train_set = set(int(i) for i in train_indices)
        test_set = set(int(i) for i in test_indices)

        overlap = train_set.intersection(test_set)

        if overlap:
            raise RuntimeError(
                f"Train/test overlap for target {_target_name(data, test_target)}: "
                f"{sorted(overlap)[:10]}"
            )

        train_by_budget[int(budget)] = sorted(train_set)

    metadata = {
        "test_target": _target_name(data, test_target),
        "test_target_tuple": tuple(test_target),
        "num_test_rows": int(len(test_indices)),
        "num_available_focal_train_rows": int(len(focal_train_pool)),
        "num_intervention_targets": int(len(nonempty_targets)),
        "budget_mode": budget_mode,
        "test_fraction": float(test_fraction),
        "num_test_per_target": (
            None if num_test_per_target is None else int(num_test_per_target)
        ),
        "include_empty_target_train": bool(include_empty_target_train),
    }

    return train_by_budget, test_indices, metadata


def run_sachs_rwm_seen_intervention_learning_curve(
    *,
    data: SachsDiscreteData,
    cpdag_edges: Sequence[Edge],
    budgets: Sequence[int],
    max_indegree: int,
    targets: Optional[Sequence[Any]] = None,
    budget_mode: str = "per_target",
    num_subsample_repeats: int = 5,
    random_seed: int = 0,
    iss: float = 1.0,
    num_posterior_samples: int = 2_000,
    score_manipulated_nodes: bool = False,
    include_empty_target_train: bool = True,
    test_fraction: float = 0.5,
    num_test_per_target: Optional[int] = None,
    show_progress: bool = True,
) -> SachsLearningCurveResult:
    """
    Sachs RWM curve where the test intervention target is seen during training.

    For each target h:
        - reserve a fixed subset of h-rows for testing;
        - use the remaining h-rows as part of the training pool;
        - at positive budget b, include up to b h-rows in training.
    """
    targets_norm = _normalise_heldout_targets(data, targets)
    groups = _indices_by_target(data)

    tasks = []

    for target in targets_norm:
        target = canonical_parent_set(target)
        test_rows = groups.get(target, [])

        if len(test_rows) == 0:
            print(f"Skipping target {_target_name(data, target)}: no rows.")
            continue

        for repeat in range(int(num_subsample_repeats)):
            tasks.append((target, repeat))

    fold_summary_rows: List[pd.DataFrame] = []
    per_row_dfs: List[pd.DataFrame] = []

    iterator = tasks

    if show_progress:
        iterator = tqdm(tasks, desc="Sachs RWM seen-intervention curve")

    for target, repeat in iterator:
        target_label = _target_name(data, target)

        if show_progress and hasattr(iterator, "set_postfix"):
            iterator.set_postfix({"target": target_label, "repeat": repeat})

        seed_seq = np.random.SeedSequence(
            [int(random_seed), int(repeat)] + [int(v) for v in target]
        )
        rng = np.random.default_rng(seed_seq)

        train_by_budget, test_indices, split_meta = (
            _make_seen_intervention_train_test_by_budget(
                data=data,
                test_target=target,
                budgets=budgets,
                rng=rng,
                budget_mode=budget_mode,
                include_empty_target_train=include_empty_target_train,
                test_fraction=test_fraction,
                num_test_per_target=num_test_per_target,
            )
        )

        target_rows_set = set(groups[target])

        for budget in sorted(train_by_budget):
            train_indices = train_by_budget[budget]

            focal_train_size = sum(
                int(i) in target_rows_set
                for i in train_indices
            )

            eval_result = run_sachs_rwm_one_budget(
                data=data,
                cpdag_edges=cpdag_edges,
                train_indices=train_indices,
                test_indices=test_indices,
                max_indegree=max_indegree,
                iss=iss,
                num_posterior_samples=num_posterior_samples,
                score_manipulated_nodes=score_manipulated_nodes,
            )

            fs = eval_result.summary.copy()
            fs.insert(0, "budget", int(budget))
            fs.insert(0, "actual_train_size", int(len(train_indices)))
            fs.insert(0, "focal_target_train_size", int(focal_train_size))
            fs.insert(0, "num_test_rows_for_target", int(len(test_indices)))
            fs.insert(0, "repeat", int(repeat))
            fs.insert(0, "test_target", target_label)
            fs.insert(0, "test_target_tuple", str(tuple(target)))

            fold_summary_rows.append(fs)

            pr = eval_result.per_row.copy()
            pr.insert(0, "budget", int(budget))
            pr.insert(0, "actual_train_size", int(len(train_indices)))
            pr.insert(0, "focal_target_train_size", int(focal_train_size))
            pr.insert(0, "num_test_rows_for_target", int(len(test_indices)))
            pr.insert(0, "repeat", int(repeat))
            pr.insert(0, "test_target", target_label)
            pr.insert(0, "test_target_tuple", str(tuple(target)))

            per_row_dfs.append(pr)

    if len(fold_summary_rows) == 0:
        raise RuntimeError("No Sachs seen-intervention RWM folds were run.")

    fold_summary = pd.concat(fold_summary_rows, ignore_index=True, sort=False)
    per_row = pd.concat(per_row_dfs, ignore_index=True, sort=False)

    aggregate_summary = aggregate_sachs_learning_curve(fold_summary)

    return SachsLearningCurveResult(
        fold_summary=fold_summary,
        aggregate_summary=aggregate_summary,
        per_row=per_row,
        metadata={
            "split": "seen_intervention",
            "budgets": list(int(b) for b in budgets),
            "budget_mode": budget_mode,
            "num_subsample_repeats": int(num_subsample_repeats),
            "random_seed": int(random_seed),
            "iss": float(iss),
            "num_posterior_samples": int(num_posterior_samples),
            "score_manipulated_nodes": bool(score_manipulated_nodes),
            "include_empty_target_train": bool(include_empty_target_train),
            "test_fraction": float(test_fraction),
            "num_test_per_target": (
                None if num_test_per_target is None else int(num_test_per_target)
            ),
            "max_indegree": int(max_indegree),
            "targets": [
                _target_name(data, t)
                for t in targets_norm
            ],
        },
    )


def run_sachs_bnlearn_mbde_seen_intervention_learning_curve(
    *,
    data: SachsDiscreteData,
    budgets: Sequence[int],
    max_indegree: int,
    targets: Optional[Sequence[Any]] = None,
    budget_mode: str = "per_target",
    num_subsample_repeats: int = 5,
    random_seed: int = 0,
    iss: float = 1.0,
    tabu: int = 50,
    score_manipulated_nodes: bool = False,
    include_empty_target_train: bool = True,
    int_to_node: Optional[Dict[int, str]] = None,
    rscript_executable: str = "Rscript",
    work_dir: str | Path = "results/sachs_bnlearn_seen_intervention",
    show_progress: bool = True,
    algorithm: str = "hc",
    test_fraction: float = 0.5,
    num_test_per_target: Optional[int] = None,
) -> SachsBnlearnLearningCurveResult:
    """
    Sachs bnlearn hc/tabu + mbde curve where the test intervention target
    is seen during training.
    """
    if algorithm not in {"hc", "tabu"}:
        raise ValueError("algorithm must be 'hc' or 'tabu'.")

    work_dir = Path(work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)

    targets_norm = _normalise_heldout_targets(data, targets)
    groups = _indices_by_target(data)

    tasks = []

    for target in targets_norm:
        target = canonical_parent_set(target)
        test_rows = groups.get(target, [])

        if len(test_rows) == 0:
            print(f"Skipping target {_target_name(data, target)}: no rows.")
            continue

        for repeat in range(int(num_subsample_repeats)):
            tasks.append((target, repeat))

    fold_summary_rows: List[pd.DataFrame] = []
    per_row_dfs: List[pd.DataFrame] = []

    iterator = tasks

    if show_progress:
        iterator = tqdm(tasks, desc=f"Sachs bnlearn {algorithm}+mbde seen-intervention")

    method_name = f"bnlearn {algorithm} + mbde"

    for target, repeat in iterator:
        target_label = _target_name(data, target)

        if show_progress and hasattr(iterator, "set_postfix"):
            iterator.set_postfix({"target": target_label, "repeat": repeat})

        seed_seq = np.random.SeedSequence(
            [int(random_seed), int(repeat)] + [int(v) for v in target]
        )
        rng = np.random.default_rng(seed_seq)

        train_by_budget, test_indices, split_meta = (
            _make_seen_intervention_train_test_by_budget(
                data=data,
                test_target=target,
                budgets=budgets,
                rng=rng,
                budget_mode=budget_mode,
                include_empty_target_train=include_empty_target_train,
                test_fraction=test_fraction,
                num_test_per_target=num_test_per_target,
            )
        )

        target_rows_set = set(groups[target])

        for budget in sorted(train_by_budget):
            train_indices = train_by_budget[budget]

            focal_train_size = sum(
                int(i) in target_rows_set
                for i in train_indices
            )

            safe_target_label = target_label.replace("+", "_").replace("/", "_")
            fold_work_dir = (
                work_dir
                / f"target_{safe_target_label}"
                / f"repeat_{int(repeat)}"
                / f"budget_{int(budget)}"
            )
            fold_work_dir.mkdir(parents=True, exist_ok=True)

            eval_result = run_sachs_bnlearn_mbde_one_budget(
                data=data,
                train_indices=train_indices,
                test_indices=test_indices,
                max_indegree=max_indegree,
                iss=iss,
                tabu=tabu,
                seed=int(random_seed + 1009 * repeat + 9176 * int(budget)),
                score_manipulated_nodes=score_manipulated_nodes,
                int_to_node=int_to_node,
                rscript_executable=rscript_executable,
                work_dir=fold_work_dir,
                algorithm=algorithm,
                method_name=method_name,
            )

            fs = eval_result.summary.copy()
            fs.insert(0, "budget", int(budget))
            fs.insert(0, "actual_train_size", int(len(train_indices)))
            fs.insert(0, "focal_target_train_size", int(focal_train_size))
            fs.insert(0, "num_test_rows_for_target", int(len(test_indices)))
            fs.insert(0, "repeat", int(repeat))
            fs.insert(0, "test_target", target_label)
            fs.insert(0, "test_target_tuple", str(tuple(target)))

            fold_summary_rows.append(fs)

            pr = eval_result.per_row.copy()
            pr.insert(0, "budget", int(budget))
            pr.insert(0, "actual_train_size", int(len(train_indices)))
            pr.insert(0, "focal_target_train_size", int(focal_train_size))
            pr.insert(0, "num_test_rows_for_target", int(len(test_indices)))
            pr.insert(0, "repeat", int(repeat))
            pr.insert(0, "test_target", target_label)
            pr.insert(0, "test_target_tuple", str(tuple(target)))
            pr.insert(0, "method", method_name)

            per_row_dfs.append(pr)

    if len(fold_summary_rows) == 0:
        raise RuntimeError("No Sachs seen-intervention bnlearn folds were run.")

    fold_summary = pd.concat(fold_summary_rows, ignore_index=True, sort=False)
    per_row = pd.concat(per_row_dfs, ignore_index=True, sort=False)

    aggregate_summary = aggregate_sachs_learning_curve(fold_summary)

    return SachsBnlearnLearningCurveResult(
        fold_summary=fold_summary,
        aggregate_summary=aggregate_summary,
        per_row=per_row,
        metadata={
            "split": "seen_intervention",
            "budgets": list(int(b) for b in budgets),
            "budget_mode": budget_mode,
            "num_subsample_repeats": int(num_subsample_repeats),
            "random_seed": int(random_seed),
            "iss": float(iss),
            "tabu": int(tabu),
            "algorithm": algorithm,
            "score_manipulated_nodes": bool(score_manipulated_nodes),
            "include_empty_target_train": bool(include_empty_target_train),
            "test_fraction": float(test_fraction),
            "num_test_per_target": (
                None if num_test_per_target is None else int(num_test_per_target)
            ),
            "max_indegree": int(max_indegree),
            "targets": [
                _target_name(data, t)
                for t in targets_norm
            ],
        },
    )


# Backwards-compatible naming option.
run_sachs_bnlearn_seen_intervention_learning_curve = (
    run_sachs_bnlearn_mbde_seen_intervention_learning_curve
)
