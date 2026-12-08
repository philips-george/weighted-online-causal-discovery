use crate::partially_directed_graph::PartiallyDirectedGraph;
use crate::weighted_sample::WeightedCpdagSampler;
use crate::weighted_scores::LocalLogScores;

/// Returns
///
///     log Z(C) = log sum_{D in EXT(C)} prod_v phi_v(Pa_D(v)).
///
/// This is a convenience wrapper around `WeightedCpdagSampler`.
pub fn log_weighted_count_cpdag(g: &PartiallyDirectedGraph, scores: LocalLogScores) -> f64 {
    WeightedCpdagSampler::init(g, scores).log_partition()
}

/// Returns Z(C) in ordinary space.
///
/// Use this only when the partition function is not too large/small.
pub fn weighted_count_cpdag(g: &PartiallyDirectedGraph, scores: LocalLogScores) -> f64 {
    log_weighted_count_cpdag(g, scores).exp()
}
