from typing import List, Optional, Sequence, Tuple

Edge = Tuple[int, int]
Dag = List[Edge]
Order = List[int]
LocalLogScore = Tuple[int, Sequence[int], float]


def mec_size(cpdag: List[Edge]) -> int:
    """
    Compute the number of DAGs in the Markov equivalence class represented by the CPDAG.

    Undirected edges are encoded by including both (a, b) and (b, a).
    Directed edges are encoded by including only (a, b).
    """
    ...


def mec_list_dags(cpdag: List[Edge]) -> List[Dag]:
    """
    List all DAGs in the Markov equivalence class represented by the CPDAG.

    Warning: this can use large amounts of memory for large MECs.
    """
    ...


def mec_list_orders(cpdag: List[Edge]) -> List[Order]:
    """
    List all DAGs, represented by topological orders, in the MEC represented by the CPDAG.

    Warning: this can use large amounts of memory for large MECs.
    """
    ...


def mec_sample_dags(cpdag: List[Edge], k: int) -> List[Dag]:
    """
    Uniformly sample k DAGs from the MEC represented by the CPDAG.
    """
    ...


def mec_sample_orders(cpdag: List[Edge], k: int) -> List[Order]:
    """
    Uniformly sample k topological orders from the MEC represented by the CPDAG.
    """
    ...


def weighted_mec_log_partition(
    cpdag: List[Edge],
    local_log_scores: List[LocalLogScore],
    max_indegree: int,
    num_vertices: Optional[int] = None,
    default_log_score: Optional[float] = None,
) -> float:
    """
    Compute

        log Z(C) = log sum_D prod_v phi_v(Pa_D(v))

    over DAG extensions D of the CPDAG.

    local_log_scores contains entries of the form

        (v, parents, log_score)

    where parents is a sequence of parent vertex ids.

    If default_log_score is None, missing parent sets have weight zero.
    If default_log_score is a float, missing legal parent sets use that log-score.
    """
    ...


class MecSampler:
    def __init__(self, cpdag: List[Edge]) -> None: ...

    def sample_dag(self) -> Dag: ...

    def sample_order(self) -> Order: ...


class WeightedMecSampler:
    def __init__(
        self,
        cpdag: List[Edge],
        local_log_scores: List[LocalLogScore],
        max_indegree: int,
        num_vertices: Optional[int] = None,
        default_log_score: Optional[float] = None,
    ) -> None:
        """
        Construct a weighted sampler over DAG extensions of a CPDAG.

        The target distribution is

            Pr(D) proportional to prod_v phi_v(Pa_D(v)).

        local_log_scores contains entries of the form

            (v, parents, log_score).

        If default_log_score is None, missing parent sets have weight zero.
        If default_log_score is a float, missing legal parent sets use that log-score.
        """
        ...

    def log_partition(self) -> float: ...

    def sample_dag(self) -> Dag: ...

    def sample_order(self) -> Order: ...

    def sample_dags(self, k: int) -> List[Dag]: ...

    def sample_orders(self, k: int) -> List[Order]: ...