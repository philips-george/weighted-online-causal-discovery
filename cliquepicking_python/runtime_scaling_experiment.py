from __future__ import annotations

import argparse
import math
import subprocess
import tempfile
import time
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd

import cliquepicking as cp


Edge = Tuple[int, int]
ParentSet = Tuple[int, ...]


try:
    from tqdm import tqdm
except Exception:
    def tqdm(iterable=None, *args, **kwargs):
        return iterable


# ---------------------------------------------------------------------
# CPDAG family
# ---------------------------------------------------------------------


def chordal_path_cpdag_edges(n: int, k: int) -> List[Edge]:
    """
    Fully undirected k-th power of a path:
        i -- j whenever 1 <= |i-j| <= k.

    In the cliquepicking convention, an undirected edge u--v is represented
    by both directed entries (u,v) and (v,u).

    This graph has O(nk) edges and bounded clique size k+1.
    """
    edges: List[Edge] = []

    for i in range(n):
        for j in range(i + 1, min(n, i + k + 1)):
            edges.append((i, j))
            edges.append((j, i))

    return edges


def local_log_weights_to_entries(
    local_log_weights: Dict[Tuple[int, ParentSet], float],
) -> List[Tuple[int, List[int], float]]:
    return [
        (int(v), list(parents), float(log_w))
        for (v, parents), log_w in local_log_weights.items()
    ]


def random_local_log_weights_for_cpdag(
    *,
    n: int,
    cpdag_edges: Sequence[Edge],
    max_indegree: int,
    seed: int,
    scale: float = 1.0,
) -> Dict[Tuple[int, ParentSet], float]:
    """
    Generate decomposable local log weights for every parent set compatible
    with the CPDAG adjacency and max_indegree.

    This isolates the weighted-MEC-sampling runtime. It does not measure
    statistical accuracy.
    """
    rng = np.random.default_rng(seed)
    edge_set = set((int(u), int(v)) for u, v in cpdag_edges)

    local_log_weights: Dict[Tuple[int, ParentSet], float] = {}

    for v in range(n):
        possible_parents = sorted(
            u for u in range(n)
            if u != v and (u, v) in edge_set
        )

        max_r = min(int(max_indegree), len(possible_parents))

        for r in range(max_r + 1):
            for parents in combinations(possible_parents, r):
                local_log_weights[(v, tuple(parents))] = float(
                    rng.normal(loc=0.0, scale=scale)
                )

    return local_log_weights


# ---------------------------------------------------------------------
# RWM runtime benchmark
# ---------------------------------------------------------------------


def benchmark_rwm_instance(
    *,
    n: int,
    k: int,
    num_samples: int,
    seed: int,
    weight_scale: float = 1.0,
) -> Dict[str, object]:
    cpdag_edges = chordal_path_cpdag_edges(n=n, k=k)

    t0 = time.perf_counter()

    local_log_weights = random_local_log_weights_for_cpdag(
        n=n,
        cpdag_edges=cpdag_edges,
        max_indegree=k,
        seed=seed,
        scale=weight_scale,
    )

    t_weights = time.perf_counter()

    entries = local_log_weights_to_entries(local_log_weights)

    sampler = cp.WeightedMecSampler(
        cpdag_edges,
        entries,
        int(k),
        num_vertices=int(n),
        default_log_score=None,
    )

    t_build = time.perf_counter()

    log_z = sampler.log_partition()

    t_logz = time.perf_counter()

    _ = sampler.sample_dag()

    t_sample_one = time.perf_counter()

    for _ in range(int(num_samples)):
        _ = sampler.sample_dag()

    t_sample_many = time.perf_counter()

    return {
        "method": "RWM exact weighted MEC sampler",
        "status": "ok",
        "n": int(n),
        "k": int(k),
        "num_samples": int(num_samples),
        "seed": int(seed),
        "num_cpdag_edge_entries": int(len(cpdag_edges)),
        "num_local_families": int(len(entries)),
        "weight_generation_sec": t_weights - t0,
        "sampler_build_sec": t_build - t_weights,
        "log_partition_sec": t_logz - t_build,
        "sample_one_sec": t_sample_one - t_logz,
        "sample_many_sec": t_sample_many - t_sample_one,
        "total_rwm_sec": t_sample_many - t0,
        "sampler_plus_logz_plus_samples_sec": t_sample_many - t_weights,
        "time_per_sample_sec": (t_sample_many - t_sample_one) / int(num_samples),
        "log10_Z": float(log_z / math.log(10.0)),
    }


# ---------------------------------------------------------------------
# Synthetic data for bnlearn timing
# ---------------------------------------------------------------------


def make_random_gaussian_data_csv(
    *,
    n: int,
    num_rows: int,
    seed: int,
    csv_path: str | Path,
) -> None:
    """
    Runtime-only synthetic data. We use independent Gaussian columns because
    the purpose here is wall-clock scaling of constrained hill-climbing, not
    predictive accuracy.
    """
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(int(num_rows), int(n)))

    columns = [f"X{i}" for i in range(n)]
    df = pd.DataFrame(x, columns=columns)

    csv_path = Path(csv_path)
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(csv_path, index=False)


def write_bnlearn_restricted_hc_script(script_path: str | Path) -> None:
    """
    R script that:
      - reads Gaussian data;
      - constructs a blacklist allowing only arcs with |i-j| <= k;
      - runs bnlearn::hc with score='bic-g';
      - writes timing metadata.
    """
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
  if (!is.null(args[[key]])) args[[key]] else default
}

args <- parse_args(commandArgs(trailingOnly = TRUE))

data_csv <- get_arg(args, "data_csv")
out_csv <- get_arg(args, "out_csv")
n <- as.integer(get_arg(args, "n"))
k <- as.integer(get_arg(args, "k"))
maxp <- as.integer(get_arg(args, "maxp", as.character(k)))
optimized <- as.logical(get_arg(args, "optimized", "TRUE"))

if (is.null(data_csv) || is.null(out_csv) || is.na(n) || is.na(k)) {
  stop("Required arguments: --data_csv, --out_csv, --n, --k")
}

t0 <- proc.time()[["elapsed"]]

df <- read.csv(data_csv, check.names = FALSE)

t_read <- proc.time()[["elapsed"]]

nodes <- names(df)

if (length(nodes) != n) {
  stop(paste("Expected", n, "columns but found", length(nodes)))
}

# Construct blacklist: all ordered pairs except self-pairs and edges in
# the k-th power path skeleton. This gives bnlearn the same skeleton-level
# restriction as the CPDAG supplied to RWM.
from_idx <- rep(seq_len(n), each = n)
to_idx <- rep(seq_len(n), times = n)

is_self <- from_idx == to_idx
is_allowed_skeleton_arc <- abs(from_idx - to_idx) <= k & !is_self

black_idx <- which(!is_self & !is_allowed_skeleton_arc)

blacklist <- data.frame(
  from = nodes[from_idx[black_idx]],
  to = nodes[to_idx[black_idx]],
  stringsAsFactors = FALSE
)

t_blacklist <- proc.time()[["elapsed"]]

fit <- hc(
  df,
  score = "bic-g",
  blacklist = blacklist,
  maxp = maxp,
  optimized = optimized,
  debug = FALSE
)

t_hc <- proc.time()[["elapsed"]]

a <- arcs(fit)
num_arcs <- ifelse(is.null(a), 0, nrow(a))

out <- data.frame(
  status = "ok",
  n = n,
  k = k,
  num_rows = nrow(df),
  num_blacklist_arcs = nrow(blacklist),
  num_learned_arcs = num_arcs,
  read_data_sec = t_read - t0,
  blacklist_sec = t_blacklist - t_read,
  hc_fit_sec = t_hc - t_blacklist,
  total_bnlearn_sec = t_hc - t0,
  optimized = optimized,
  maxp = maxp
)

write.csv(out, out_csv, row.names = FALSE)
'''

    script_path.write_text(script)


def benchmark_bnlearn_hc_instance(
    *,
    n: int,
    k: int,
    num_rows: int,
    seed: int,
    rscript_executable: str = "Rscript",
    timeout_seconds: float = 600.0,
    work_dir: str | Path = "results/runtime_scaling/bnlearn_tmp",
) -> Dict[str, object]:
    work_dir = Path(work_dir) / f"n_{n}_k_{k}_seed_{seed}"
    work_dir.mkdir(parents=True, exist_ok=True)

    data_csv = work_dir / "data.csv"
    script_path = work_dir / "run_bnlearn_hc_restricted.R"
    out_csv = work_dir / "bnlearn_runtime.csv"
    stdout_path = work_dir / "stdout.txt"
    stderr_path = work_dir / "stderr.txt"

    make_random_gaussian_data_csv(
        n=n,
        num_rows=num_rows,
        seed=seed,
        csv_path=data_csv,
    )

    write_bnlearn_restricted_hc_script(script_path)

    cmd = [
        rscript_executable,
        str(script_path),
        f"--data_csv={data_csv}",
        f"--out_csv={out_csv}",
        f"--n={int(n)}",
        f"--k={int(k)}",
        f"--maxp={int(k)}",
        "--optimized=TRUE",
    ]

    t0 = time.perf_counter()

    try:
        completed = subprocess.run(
            cmd,
            check=False,
            capture_output=True,
            text=True,
            timeout=float(timeout_seconds),
        )

        elapsed = time.perf_counter() - t0

        stdout_path.write_text(completed.stdout or "")
        stderr_path.write_text(completed.stderr or "")

        if completed.returncode != 0:
            return {
                "method": "bnlearn hc restricted",
                "status": "error",
                "n": int(n),
                "k": int(k),
                "num_rows": int(num_rows),
                "seed": int(seed),
                "timeout_seconds": float(timeout_seconds),
                "wall_clock_sec": float(elapsed),
                "returncode": int(completed.returncode),
                "work_dir": str(work_dir),
            }

        out = pd.read_csv(out_csv).iloc[0].to_dict()
        out.update(
            {
                "method": "bnlearn hc restricted",
                "status": "ok",
                "seed": int(seed),
                "timeout_seconds": float(timeout_seconds),
                "wall_clock_sec": float(elapsed),
                "work_dir": str(work_dir),
            }
        )
        return out

    except subprocess.TimeoutExpired as e:
        elapsed = time.perf_counter() - t0

        stdout_path.write_text(e.stdout or "")
        stderr_path.write_text(e.stderr or "")

        return {
            "method": "bnlearn hc restricted",
            "status": "timeout",
            "n": int(n),
            "k": int(k),
            "num_rows": int(num_rows),
            "seed": int(seed),
            "timeout_seconds": float(timeout_seconds),
            "wall_clock_sec": float(elapsed),
            "work_dir": str(work_dir),
        }


# ---------------------------------------------------------------------
# Full experiment driver
# ---------------------------------------------------------------------


def run_runtime_scaling_experiment(
    *,
    n_values_rwm: Sequence[int],
    n_values_bnlearn: Sequence[int],
    k_values: Sequence[int],
    repeats: int = 3,
    num_rwm_samples: int = 1000,
    num_bnlearn_rows: int = 500,
    rscript_executable: str = "Rscript",
    bnlearn_timeout_seconds: float = 600.0,
    output_dir: str | Path = "results/runtime_scaling",
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    rwm_rows: List[Dict[str, object]] = []
    bnlearn_rows: List[Dict[str, object]] = []

    rwm_tasks = [
        (n, k, repeat)
        for k in k_values
        for n in n_values_rwm
        for repeat in range(repeats)
    ]

    for n, k, repeat in tqdm(rwm_tasks, desc="RWM scaling"):
        seed = 10_000_000 + 100_000 * int(k) + 1000 * int(n) + int(repeat)

        try:
            row = benchmark_rwm_instance(
                n=int(n),
                k=int(k),
                num_samples=int(num_rwm_samples),
                seed=int(seed),
            )
        except Exception as e:
            row = {
                "method": "RWM exact weighted MEC sampler",
                "status": "error",
                "n": int(n),
                "k": int(k),
                "seed": int(seed),
                "error": repr(e),
            }

        rwm_rows.append(row)

        pd.DataFrame(rwm_rows).to_csv(
            output_dir / "rwm_scaling_raw.csv",
            index=False,
        )

    bnlearn_tasks = [
        (n, k, repeat)
        for k in k_values
        for n in n_values_bnlearn
        for repeat in range(repeats)
    ]

    for n, k, repeat in tqdm(bnlearn_tasks, desc="bnlearn scaling"):
        seed = 20_000_000 + 100_000 * int(k) + 1000 * int(n) + int(repeat)

        row = benchmark_bnlearn_hc_instance(
            n=int(n),
            k=int(k),
            num_rows=int(num_bnlearn_rows),
            seed=int(seed),
            rscript_executable=rscript_executable,
            timeout_seconds=float(bnlearn_timeout_seconds),
            work_dir=output_dir / "bnlearn_tmp",
        )

        bnlearn_rows.append(row)

        pd.DataFrame(bnlearn_rows).to_csv(
            output_dir / "bnlearn_scaling_raw.csv",
            index=False,
        )

    rwm_df = pd.DataFrame(rwm_rows)
    bnlearn_df = pd.DataFrame(bnlearn_rows)

    rwm_df.to_csv(output_dir / "rwm_scaling_raw.csv", index=False)
    bnlearn_df.to_csv(output_dir / "bnlearn_scaling_raw.csv", index=False)

    return rwm_df, bnlearn_df


def summarize_runtime_results(
    rwm_df: pd.DataFrame,
    bnlearn_df: pd.DataFrame,
) -> pd.DataFrame:
    rwm_ok = rwm_df[rwm_df["status"] == "ok"].copy()
    bn_ok = bnlearn_df[bnlearn_df["status"] == "ok"].copy()

    rwm_summary = (
        rwm_ok
        .groupby(["method", "n", "k"])
        .agg(
            mean_sec=("sampler_plus_logz_plus_samples_sec", "mean"),
            std_sec=("sampler_plus_logz_plus_samples_sec", "std"),
            count=("sampler_plus_logz_plus_samples_sec", "count"),
        )
        .reset_index()
    )

    bn_summary = (
        bn_ok
        .groupby(["method", "n", "k"])
        .agg(
            mean_sec=("total_bnlearn_sec", "mean"),
            std_sec=("total_bnlearn_sec", "std"),
            count=("total_bnlearn_sec", "count"),
        )
        .reset_index()
    )

    summary = pd.concat([rwm_summary, bn_summary], ignore_index=True, sort=False)
    summary["se_sec"] = summary["std_sec"] / np.sqrt(summary["count"])

    return summary.sort_values(["k", "n", "method"]).reset_index(drop=True)


def plot_runtime_summary(summary: pd.DataFrame) -> None:
    import matplotlib.pyplot as plt

    plt.figure(figsize=(7.5, 4.5))

    for (method, k), g in summary.groupby(["method", "k"]):
        g = g.sort_values("n")
        label = f"{method}, k={k}"
        plt.plot(g["n"], g["mean_sec"], marker="o", label=label)

    plt.xscale("log")
    plt.yscale("log")
    plt.xlabel("Number of variables")
    plt.ylabel("Runtime seconds")
    plt.title("Runtime scaling conditional on supplied CPDAG")
    plt.legend(fontsize=8)
    plt.tight_layout()
    plt.show()


# ---------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------


def parse_int_list(s: str) -> List[int]:
    return [int(x) for x in s.split(",") if x.strip()]


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument("--output_dir", type=str, default="results/runtime_scaling")
    parser.add_argument("--rscript", type=str, default="Rscript")
    parser.add_argument("--bnlearn_timeout", type=float, default=600.0)

    parser.add_argument("--n_rwm", type=str, default="100,200,500,1000,2000,5000")
    parser.add_argument("--n_bnlearn", type=str, default="100,200,500,1000")
    parser.add_argument("--k_values", type=str, default="2,3,4")

    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--num_rwm_samples", type=int, default=1000)
    parser.add_argument("--num_bnlearn_rows", type=int, default=500)

    args = parser.parse_args()

    rwm_df, bnlearn_df = run_runtime_scaling_experiment(
        n_values_rwm=parse_int_list(args.n_rwm),
        n_values_bnlearn=parse_int_list(args.n_bnlearn),
        k_values=parse_int_list(args.k_values),
        repeats=args.repeats,
        num_rwm_samples=args.num_rwm_samples,
        num_bnlearn_rows=args.num_bnlearn_rows,
        rscript_executable=args.rscript,
        bnlearn_timeout_seconds=args.bnlearn_timeout,
        output_dir=args.output_dir,
    )

    summary = summarize_runtime_results(rwm_df, bnlearn_df)
    summary.to_csv(Path(args.output_dir) / "runtime_scaling_summary.csv", index=False)

    print(summary)


if __name__ == "__main__":
    main()