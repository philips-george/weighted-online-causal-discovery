use cliquepicking_rs::{
    count, enumerate,
    partially_directed_graph::PartiallyDirectedGraph,
    sample::CpdagSampler as RustCpdagSampler,
    weighted_sample::WeightedCpdagSampler as RustWeightedCpdagSampler,
    weighted_scores::LocalLogScores,
};
use num_bigint::BigUint;
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use rand::thread_rng;

fn infer_num_vertices(
    cpdag: &[(usize, usize)],
    num_vertices: Option<usize>,
) -> PyResult<usize> {
    let min_n = cpdag
        .iter()
        .flat_map(|&(u, v)| [u, v])
        .max()
        .map(|x| x + 1)
        .unwrap_or(0);

    match num_vertices {
        Some(n) => {
            if n < min_n {
                Err(PyValueError::new_err(format!(
                    "num_vertices={} is too small for the largest vertex id in cpdag; need at least {}",
                    n, min_n
                )))
            } else {
                Ok(n)
            }
        }
        None => Ok(min_n),
    }
}

fn graph_from_cpdag(
    cpdag: &[(usize, usize)],
    num_vertices: Option<usize>,
) -> PyResult<PartiallyDirectedGraph> {
    let n = infer_num_vertices(cpdag, num_vertices)?;
    Ok(PartiallyDirectedGraph::from_edge_list(cpdag.to_vec(), n))
}

fn build_local_log_scores(
    n: usize,
    max_indegree: usize,
    entries: Vec<(usize, Vec<usize>, f64)>,
    default_log_score: Option<f64>,
) -> PyResult<LocalLogScores> {
    let mut scores = match default_log_score {
        Some(x) => {
            if x.is_nan() || x == f64::INFINITY {
                return Err(PyValueError::new_err(
                    "default_log_score must be finite or -inf; NaN/+inf are not allowed",
                ));
            }
            LocalLogScores::with_default(n, max_indegree, x)
        }
        None => LocalLogScores::new(n, max_indegree),
    };

    for (v, parents, log_score) in entries {
        if v >= n {
            return Err(PyValueError::new_err(format!(
                "score entry has vertex {}, but num_vertices={}",
                v, n
            )));
        }

        if log_score.is_nan() || log_score == f64::INFINITY {
            return Err(PyValueError::new_err(
                "local log-scores must be finite or -inf; NaN/+inf are not allowed",
            ));
        }

        for &p in &parents {
            if p >= n {
                return Err(PyValueError::new_err(format!(
                    "score entry for vertex {} contains parent {}, but num_vertices={}",
                    v, p, n
                )));
            }
        }

        scores.set(v, parents, log_score);
    }

    Ok(scores)
}

fn directed_graph_edges_sorted(
    g: &cliquepicking_rs::directed_graph::DirectedGraph,
) -> Vec<(usize, usize)> {
    let mut edges = g.to_edge_list();
    edges.sort_unstable();
    edges
}

#[pyfunction]
fn mec_size(cpdag: Vec<(usize, usize)>) -> PyResult<BigUint> {
    let g = graph_from_cpdag(&cpdag, None)?;
    Ok(count::count_cpdag(&g))
}

#[pyfunction]
fn mec_list_dags(cpdag: Vec<(usize, usize)>) -> PyResult<Vec<Vec<(usize, usize)>>> {
    let g = graph_from_cpdag(&cpdag, None)?;
    let dags = enumerate::list_cpdag(&g);

    Ok(dags
        .iter()
        .map(directed_graph_edges_sorted)
        .collect::<Vec<_>>())
}

#[pyfunction]
fn mec_list_orders(cpdag: Vec<(usize, usize)>) -> PyResult<Vec<Vec<usize>>> {
    let g = graph_from_cpdag(&cpdag, None)?;
    Ok(enumerate::list_cpdag_orders(&g))
}

#[pyfunction]
fn mec_sample_dags(
    cpdag: Vec<(usize, usize)>,
    k: usize,
) -> PyResult<Vec<Vec<(usize, usize)>>> {
    let g = graph_from_cpdag(&cpdag, None)?;
    let sampler = RustCpdagSampler::init(&g);

    let mut rng = thread_rng();

    Ok((0..k)
        .map(|_| directed_graph_edges_sorted(&sampler.sample_dag(&mut rng)))
        .collect())
}

#[pyfunction]
fn mec_sample_orders(cpdag: Vec<(usize, usize)>, k: usize) -> PyResult<Vec<Vec<usize>>> {
    let g = graph_from_cpdag(&cpdag, None)?;
    let sampler = RustCpdagSampler::init(&g);

    let mut rng = thread_rng();

    Ok((0..k).map(|_| sampler.sample_order(&mut rng)).collect())
}

#[pyfunction]
#[pyo3(signature = (cpdag, local_log_scores, max_indegree, num_vertices=None, default_log_score=None))]
fn weighted_mec_log_partition(
    cpdag: Vec<(usize, usize)>,
    local_log_scores: Vec<(usize, Vec<usize>, f64)>,
    max_indegree: usize,
    num_vertices: Option<usize>,
    default_log_score: Option<f64>,
) -> PyResult<f64> {
    let n = infer_num_vertices(&cpdag, num_vertices)?;
    let g = PartiallyDirectedGraph::from_edge_list(cpdag, n);

    let scores = build_local_log_scores(n, max_indegree, local_log_scores, default_log_score)?;

    let sampler = RustWeightedCpdagSampler::init(&g, scores);
    Ok(sampler.log_partition())
}

#[pyclass(name = "MecSampler")]
struct PyMecSampler {
    inner: RustCpdagSampler,
}

#[pymethods]
impl PyMecSampler {
    #[new]
    fn new(cpdag: Vec<(usize, usize)>) -> PyResult<Self> {
        let g = graph_from_cpdag(&cpdag, None)?;
        Ok(Self {
            inner: RustCpdagSampler::init(&g),
        })
    }

    fn sample_dag(&self) -> Vec<(usize, usize)> {
        let mut rng = thread_rng();
        directed_graph_edges_sorted(&self.inner.sample_dag(&mut rng))
    }

    fn sample_order(&self) -> Vec<usize> {
        let mut rng = thread_rng();
        self.inner.sample_order(&mut rng)
    }
}

#[pyclass(name = "WeightedMecSampler")]
struct PyWeightedMecSampler {
    inner: RustWeightedCpdagSampler,
}

#[pymethods]
impl PyWeightedMecSampler {
    #[new]
    #[pyo3(signature = (cpdag, local_log_scores, max_indegree, num_vertices=None, default_log_score=None))]
    fn new(
        cpdag: Vec<(usize, usize)>,
        local_log_scores: Vec<(usize, Vec<usize>, f64)>,
        max_indegree: usize,
        num_vertices: Option<usize>,
        default_log_score: Option<f64>,
    ) -> PyResult<Self> {
        let n = infer_num_vertices(&cpdag, num_vertices)?;
        let g = PartiallyDirectedGraph::from_edge_list(cpdag, n);

        let scores = build_local_log_scores(n, max_indegree, local_log_scores, default_log_score)?;

        Ok(Self {
            inner: RustWeightedCpdagSampler::init(&g, scores),
        })
    }

    fn log_partition(&self) -> f64 {
        self.inner.log_partition()
    }

    fn sample_dag(&self) -> Vec<(usize, usize)> {
        let mut rng = thread_rng();
        directed_graph_edges_sorted(&self.inner.sample_dag(&mut rng))
    }

    fn sample_order(&self) -> Vec<usize> {
        let mut rng = thread_rng();
        self.inner.sample_order(&mut rng)
    }

    fn sample_dags(&self, k: usize) -> Vec<Vec<(usize, usize)>> {
        let mut rng = thread_rng();

        (0..k)
            .map(|_| directed_graph_edges_sorted(&self.inner.sample_dag(&mut rng)))
            .collect()
    }

    fn sample_orders(&self, k: usize) -> Vec<Vec<usize>> {
        let mut rng = thread_rng();

        (0..k)
            .map(|_| self.inner.sample_order(&mut rng))
            .collect()
    }
}

#[pymodule]
fn cliquepicking(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(mec_size, m)?)?;
    m.add_function(wrap_pyfunction!(mec_list_dags, m)?)?;
    m.add_function(wrap_pyfunction!(mec_list_orders, m)?)?;
    m.add_function(wrap_pyfunction!(mec_sample_dags, m)?)?;
    m.add_function(wrap_pyfunction!(mec_sample_orders, m)?)?;
    m.add_function(wrap_pyfunction!(weighted_mec_log_partition, m)?)?;

    m.add_class::<PyMecSampler>()?;
    m.add_class::<PyWeightedMecSampler>()?;

    Ok(())
}