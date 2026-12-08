use rand::Rng;
use std::collections::HashMap;

pub const LOG_ZERO: f64 = f64::NEG_INFINITY;

pub fn logsumexp(xs: &[f64]) -> f64 {
    if xs.is_empty() {
        return LOG_ZERO;
    }

    let m = xs.iter().copied().fold(LOG_ZERO, f64::max);
    if !m.is_finite() {
        return LOG_ZERO;
    }

    m + xs.iter().map(|x| (x - m).exp()).sum::<f64>().ln()
}

pub fn logaddexp(a: f64, b: f64) -> f64 {
    if a == LOG_ZERO {
        return b;
    }
    if b == LOG_ZERO {
        return a;
    }

    let m = a.max(b);
    m + ((a - m).exp() + (b - m).exp()).ln()
}

fn canonical_parent_set(mut parents: Vec<usize>) -> Vec<usize> {
    parents.sort_unstable();
    parents.dedup();
    parents
}

/// Stores local log-scores of the form
///
///     log phi_v(Pa)
///
/// where v is a global vertex id and Pa is a sorted global parent set.
///
/// If `default_log_score` is None, missing parent sets have weight zero.
/// If `default_log_score` is Some(c), missing parent sets have log-score c,
/// provided they obey the max-indegree constraint.
#[derive(Clone, Debug)]
pub struct LocalLogScores {
    pub n: usize,
    pub max_indegree: usize,
    default_log_score: Option<f64>,
    scores: HashMap<(usize, Vec<usize>), f64>,
}

impl LocalLogScores {
    pub fn new(n: usize, max_indegree: usize) -> Self {
        Self {
            n,
            max_indegree,
            default_log_score: None,
            scores: HashMap::new(),
        }
    }

    /// Useful for testing: if default_log_score = 0.0, every legal parent set
    /// has weight 1 unless explicitly overwritten.
    pub fn with_default(n: usize, max_indegree: usize, default_log_score: f64) -> Self {
        Self {
            n,
            max_indegree,
            default_log_score: Some(default_log_score),
            scores: HashMap::new(),
        }
    }

    pub fn from_entries(
        n: usize,
        max_indegree: usize,
        entries: Vec<(usize, Vec<usize>, f64)>,
    ) -> Self {
        let mut out = Self::new(n, max_indegree);
        for (v, parents, log_score) in entries {
            out.set(v, parents, log_score);
        }
        out
    }

    pub fn set(&mut self, v: usize, parents: Vec<usize>, log_score: f64) {
        assert!(v < self.n, "vertex id out of range");
        let parents = canonical_parent_set(parents);
        self.scores.insert((v, parents), log_score);
    }

    pub fn get(&self, v: usize, parents: Vec<usize>) -> f64 {
        if v >= self.n {
            return LOG_ZERO;
        }

        let parents = canonical_parent_set(parents);

        if parents.len() > self.max_indegree {
            return LOG_ZERO;
        }

        if let Some(&score) = self.scores.get(&(v, parents)) {
            score
        } else {
            self.default_log_score.unwrap_or(LOG_ZERO)
        }
    }
}

/// A simple O(k) categorical sampler over log-weights.
/// This is deliberately simple for correctness; optimize later if needed.
#[derive(Clone, Debug)]
pub struct LogCategorical {
    pub log_weights: Vec<f64>,
    pub log_total: f64,
}

impl LogCategorical {
    pub fn new(log_weights: Vec<f64>) -> Self {
        let log_total = logsumexp(&log_weights);
        Self {
            log_weights,
            log_total,
        }
    }

    pub fn is_empty_or_zero(&self) -> bool {
        self.log_weights.is_empty() || !self.log_total.is_finite()
    }

    pub fn sample<R: Rng + ?Sized>(&self, rng: &mut R) -> usize {
        assert!(
            !self.is_empty_or_zero(),
            "attempted to sample from an empty/zero LogCategorical distribution"
        );

        let u = rng.gen::<f64>();
        let mut cumulative = 0.0;
        let mut last_positive = 0;

        for (i, &lw) in self.log_weights.iter().enumerate() {
            if !lw.is_finite() {
                continue;
            }

            let p = (lw - self.log_total).exp();
            if p > 0.0 {
                last_positive = i;
            }

            cumulative += p;
            if u <= cumulative {
                return i;
            }
        }

        // Numerical fallback.
        last_positive
    }
}
