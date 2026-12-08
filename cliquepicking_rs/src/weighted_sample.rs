use rand::Rng;
use std::collections::VecDeque;

use crate::clique_tree::CliqueTree;
use crate::directed_graph::DirectedGraph;
use crate::graph::Graph;
use crate::index_set::IndexSet;
use crate::lazy_tokens::LazyTokens;
use crate::partially_directed_graph::PartiallyDirectedGraph;
use crate::weighted_scores::{logsumexp, LocalLogScores, LogCategorical, LOG_ZERO};

#[derive(Clone, Debug)]
struct HkTable {
    /// Local vertex ids in R = clique \ separator.
    vertices: Vec<usize>,

    /// Local vertex ids in the inherited separator.
    separator: Vec<usize>,

    /// forbidden[mask] means that this prefix mask is disallowed.
    forbidden: Vec<bool>,

    /// suffix[mask] = log total weight of completions after prefix mask.
    suffix: Vec<f64>,

    log_total: f64,
}

#[derive(Clone, Debug)]
struct WeightedRootChoice {
    clique_id: usize,
    hk: HkTable,
    log_children_z: f64,
    log_total: f64,
}

#[derive(Clone, Debug)]
struct WeightedSubproblem {
    choices: Vec<WeightedRootChoice>,
    categorical: LogCategorical,
    log_z: f64,
}

#[derive(Clone, Debug)]
struct WeightedComponentSampler {
    n_local: usize,

    /// local id -> global id
    global_vertices: Vec<usize>,

    clique_tree: CliqueTree,
    separators: Vec<IndexSet>,
    flowers: Vec<IndexSet>,
    forbidden_sets: Vec<Vec<(usize, usize, usize)>>,

    subproblems: Vec<Option<WeightedSubproblem>>,

    /// fixed_parents_global[v] are directed CPDAG parents of global vertex v.
    fixed_parents_global: Vec<Vec<usize>>,

    scores: LocalLogScores,
}

impl WeightedComponentSampler {
    fn init(
        g: &Graph,
        global_vertices: Vec<usize>,
        scores: LocalLogScores,
        fixed_parents_global: Vec<Vec<usize>>,
    ) -> Self {
        let clique_tree = CliqueTree::from(g);

        let mut separators = clique_tree.separators();
        separators.push(IndexSet::from_sorted(Vec::new()));

        let mut flowers = clique_tree.flowers(&separators);
        flowers.push(IndexSet::from_sorted((0..clique_tree.tree.n).collect()));

        let forbidden_sets = clique_tree.forbidden_sets(&separators, &flowers);
        let num_subproblems = flowers.len();

        let mut sampler = Self {
            n_local: g.n,
            global_vertices,
            clique_tree,
            separators,
            flowers,
            forbidden_sets,
            subproblems: vec![None; num_subproblems],
            fixed_parents_global,
            scores,
        };

        let root_subproblem = num_subproblems - 1;
        sampler.rec_log_count(root_subproblem);

        sampler
    }

    fn log_partition(&self) -> f64 {
        self.subproblems
            .last()
            .and_then(|x| x.as_ref())
            .map(|x| x.log_z)
            .unwrap_or(LOG_ZERO)
    }

    fn rec_log_count(&mut self, subproblem: usize) -> f64 {
        if let Some(sp) = &self.subproblems[subproblem] {
            return sp.log_z;
        }

        let flower = self.flowers[subproblem].clone();
        let separator = self.separators[subproblem].clone();

        let mut choices = Vec::new();
        let mut log_choice_weights = Vec::new();

        // Same role as the `pre` array in the unweighted code, but in log-space.
        let mut pre: Vec<Option<f64>> = vec![None; 2 * self.clique_tree.tree.n.saturating_sub(1)];

        for &clique_id in &flower {
            let hk = self.build_hk_table(clique_id, &separator, &flower);

            if !hk.log_total.is_finite() {
                continue;
            }

            let mut visited = LazyTokens::new(self.clique_tree.tree.n);
            let mut considered = LazyTokens::new(self.clique_tree.tree.n);

            visited.prepare();
            considered.prepare();
            visited.set(clique_id);
            considered.set(clique_id);

            let log_children_z = self.rec_log_count_traversal(
                &flower,
                clique_id,
                &mut pre,
                &mut visited,
                &mut considered,
            );

            visited.restore();
            considered.restore();

            if !log_children_z.is_finite() {
                continue;
            }

            let log_total = hk.log_total + log_children_z;

            choices.push(WeightedRootChoice {
                clique_id,
                hk,
                log_children_z,
                log_total,
            });
            log_choice_weights.push(log_total);
        }

        let categorical = LogCategorical::new(log_choice_weights);
        let log_z = categorical.log_total;

        self.subproblems[subproblem] = Some(WeightedSubproblem {
            choices,
            categorical,
            log_z,
        });

        log_z
    }

    fn rec_log_count_traversal(
        &mut self,
        flower: &IndexSet,
        clique_id: usize,
        pre: &mut Vec<Option<f64>>,
        visited: &mut LazyTokens,
        considered: &mut LazyTokens,
    ) -> f64 {
        visited.set(clique_id);

        let mut log_product = 0.0;
        let neighbors: Vec<usize> = self
            .clique_tree
            .tree
            .neighbors(clique_id)
            .copied()
            .collect();

        for next_clique_id in neighbors {
            if !flower.contains(next_clique_id) {
                continue;
            }

            let edge_id = self.clique_tree.get_edge_id(clique_id, next_clique_id);

            if !visited.check(next_clique_id) && !considered.check(next_clique_id) {
                if let Some(cached) = pre[edge_id] {
                    visited.set(next_clique_id);
                    log_product += cached;
                } else {
                    let next_flower_result = self.rec_log_count(edge_id);

                    let child_flower = self.flowers[edge_id].clone();
                    for &new_clique_id in &child_flower {
                        considered.set(new_clique_id);
                    }

                    let remaining_subtree_result = self.rec_log_count_traversal(
                        flower,
                        next_clique_id,
                        pre,
                        visited,
                        considered,
                    );

                    let total = next_flower_result + remaining_subtree_result;
                    pre[edge_id] = Some(total);
                    log_product += total;
                }
            } else if !visited.check(next_clique_id) {
                log_product +=
                    self.rec_log_count_traversal(flower, next_clique_id, pre, visited, considered);
            }
        }

        log_product
    }

    fn build_hk_table(&self, clique_id: usize, separator: &IndexSet, flower: &IndexSet) -> HkTable {
        let clique = &self.clique_tree.cliques[clique_id];
        let remaining = clique.set_difference(separator);
        let vertices = remaining.to_vec();
        let separator_vec = separator.to_vec();

        let k = vertices.len();
        assert!(
            k < usize::BITS as usize,
            "root block too large for usize bitmask"
        );

        let num_masks = 1usize << k;
        let full_mask = num_masks - 1;

        let mut bit_pos = vec![usize::MAX; self.n_local];
        for (j, &u) in vertices.iter().enumerate() {
            bit_pos[u] = j;
        }

        let mut forbidden = vec![false; num_masks];

        for &(u, v, size) in &self.forbidden_sets[clique_id] {
            if !flower.contains(u) || !flower.contains(v) {
                break;
            }

            if size <= separator.len() {
                break;
            }

            let edge_id = self.clique_tree.get_edge_id(u, v);
            let forbidden_prefix = self.separators[edge_id].set_difference(separator);

            let mut mask = 0usize;
            let mut ok = true;

            for &x in &forbidden_prefix {
                if x >= bit_pos.len() || bit_pos[x] == usize::MAX {
                    ok = false;
                    break;
                }

                mask |= 1usize << bit_pos[x];
            }

            if ok {
                forbidden[mask] = true;
            }
        }

        let mut suffix = vec![LOG_ZERO; num_masks];

        if !forbidden[full_mask] {
            suffix[full_mask] = 0.0;
        }

        for mask in (0..full_mask).rev() {
            if forbidden[mask] {
                suffix[mask] = LOG_ZERO;
                continue;
            }

            let mut vals = Vec::new();

            for j in 0..k {
                let bit = 1usize << j;

                if (mask & bit) != 0 {
                    continue;
                }

                let next_mask = mask | bit;

                if forbidden[next_mask] {
                    continue;
                }

                if !suffix[next_mask].is_finite() {
                    continue;
                }

                let v_local = vertices[j];
                let v_global = self.global_vertices[v_local];
                let parents = self.parent_set_for_next(v_local, &separator_vec, &vertices, mask);

                let log_score = self.scores.get(v_global, parents);

                if log_score.is_finite() {
                    vals.push(log_score + suffix[next_mask]);
                }
            }

            suffix[mask] = logsumexp(&vals);
        }

        let log_total = suffix[0];

        HkTable {
            vertices,
            separator: separator_vec,
            forbidden,
            suffix,
            log_total,
        }
    }

    fn parent_set_for_next(
        &self,
        v_local: usize,
        separator_local: &[usize],
        root_vertices: &[usize],
        prefix_mask: usize,
    ) -> Vec<usize> {
        let v_global = self.global_vertices[v_local];
        let mut parents = self.fixed_parents_global[v_global].clone();

        for &q_local in separator_local {
            parents.push(self.global_vertices[q_local]);
        }

        for (j, &u_local) in root_vertices.iter().enumerate() {
            if (prefix_mask & (1usize << j)) != 0 {
                parents.push(self.global_vertices[u_local]);
            }
        }

        parents.sort_unstable();
        parents.dedup();
        parents
    }

    fn sample_ordering<R: Rng + ?Sized>(&self, rng: &mut R) -> Vec<usize> {
        self.rec_sample_ordering(
            self.flowers.len() - 1,
            &mut LazyTokens::new(self.clique_tree.tree.n),
            &mut LazyTokens::new(self.clique_tree.tree.n),
            rng,
        )
    }

    fn rec_sample_ordering<R: Rng + ?Sized>(
        &self,
        subproblem: usize,
        visited: &mut LazyTokens,
        considered: &mut LazyTokens,
        rng: &mut R,
    ) -> Vec<usize> {
        let sp = self.subproblems[subproblem]
            .as_ref()
            .expect("subproblem was not initialized");

        let choice_idx = sp.categorical.sample(rng);
        let choice = sp.choices[choice_idx].clone();

        let clique_id = choice.clique_id;
        let flower = self.flowers[subproblem].clone();

        let mut ordering = self.sample_hk_ordering(&choice.hk, rng);

        let mut queue = VecDeque::new();
        queue.push_back(clique_id);

        visited.prepare();
        considered.prepare();

        visited.set(clique_id);
        considered.set(clique_id);

        while let Some(u) = queue.pop_front() {
            let neighbors: Vec<usize> = self.clique_tree.tree.neighbors(u).copied().collect();

            for v in neighbors {
                if !flower.contains(v) {
                    continue;
                }

                if !visited.check(v) {
                    queue.push_back(v);
                    visited.set(v);
                }

                if !considered.check(v) {
                    let new_flower_id = self.clique_tree.get_edge_id(u, v);

                    let mut child_ordering =
                        self.rec_sample_ordering(new_flower_id, visited, considered, rng);

                    ordering.append(&mut child_ordering);

                    let child_flower = self.flowers[new_flower_id].clone();
                    for &new_clique_id in &child_flower {
                        considered.set(new_clique_id);
                    }
                }
            }
        }

        visited.restore();
        considered.restore();

        ordering
    }

    fn sample_hk_ordering<R: Rng + ?Sized>(&self, hk: &HkTable, rng: &mut R) -> Vec<usize> {
        let k = hk.vertices.len();

        if k == 0 {
            return Vec::new();
        }

        let mut out = Vec::with_capacity(k);
        let mut mask = 0usize;
        let full_mask = (1usize << k) - 1;

        while mask != full_mask {
            let mut candidate_vertices = Vec::new();
            let mut log_weights = Vec::new();

            for j in 0..k {
                let bit = 1usize << j;

                if (mask & bit) != 0 {
                    continue;
                }

                let next_mask = mask | bit;

                if hk.forbidden[next_mask] {
                    continue;
                }

                if !hk.suffix[next_mask].is_finite() {
                    continue;
                }

                let v_local = hk.vertices[j];
                let v_global = self.global_vertices[v_local];
                let parents = self.parent_set_for_next(v_local, &hk.separator, &hk.vertices, mask);

                let log_score = self.scores.get(v_global, parents);

                if log_score.is_finite() {
                    candidate_vertices.push(v_local);
                    log_weights.push(log_score + hk.suffix[next_mask]);
                }
            }

            let cat = LogCategorical::new(log_weights);
            let chosen = cat.sample(rng);
            let v_local = candidate_vertices[chosen];

            out.push(v_local);

            let bit_index = hk
                .vertices
                .iter()
                .position(|&u| u == v_local)
                .expect("sampled vertex not found in HK table");

            mask |= 1usize << bit_index;
        }

        out
    }
}

pub struct WeightedCpdagSampler {
    samplers: Vec<WeightedComponentSampler>,
    ordered_comps: Vec<Vec<usize>>,
    undirected_subgraph: Graph,
    directed_subgraph: DirectedGraph,
    log_partition: f64,
}

impl WeightedCpdagSampler {
    pub fn init(g: &PartiallyDirectedGraph, scores: LocalLogScores) -> Self {
        assert_eq!(
            g.n, scores.n,
            "number of graph vertices and score-table vertices do not match"
        );

        let undirected_subgraph = g.undirected_subgraph();
        let directed_subgraph = g.directed_subgraph();

        let fixed_parents_global = fixed_parents_from_directed_graph(&directed_subgraph);

        let (subgraphs, comps) = undirected_subgraph.connected_components();

        let mut vertex_comp = vec![0; g.n];
        for (i, comp) in comps.iter().enumerate() {
            for &v in comp {
                vertex_comp[v] = i;
            }
        }

        let mut visited = vec![false; comps.len()];
        let mut ordered_comps = Vec::new();
        let mut samplers = Vec::new();

        for v in directed_subgraph.topological_order() {
            let comp_id = vertex_comp[v];

            if !visited[comp_id] {
                ordered_comps.push(comps[comp_id].clone());

                let sampler = WeightedComponentSampler::init(
                    &subgraphs[comp_id],
                    comps[comp_id].clone(),
                    scores.clone(),
                    fixed_parents_global.clone(),
                );

                samplers.push(sampler);
                visited[comp_id] = true;
            }
        }

        let log_partition = samplers.iter().map(|s| s.log_partition()).sum();

        Self {
            samplers,
            ordered_comps,
            undirected_subgraph,
            directed_subgraph,
            log_partition,
        }
    }

    pub fn log_partition(&self) -> f64 {
        self.log_partition
    }

    pub fn sample_order<R: Rng + ?Sized>(&self, rng: &mut R) -> Vec<usize> {
        let mut order = Vec::new();

        for (i, sampler) in self.samplers.iter().enumerate() {
            sampler
                .sample_ordering(rng)
                .iter()
                .map(|&u_local| self.ordered_comps[i][u_local])
                .for_each(|u_global| order.push(u_global));
        }

        order
    }

    pub fn sample_dag<R: Rng + ?Sized>(&self, rng: &mut R) -> DirectedGraph {
        let order = self.sample_order(rng);

        let mut inv_order = vec![0; self.undirected_subgraph.n];
        order
            .iter()
            .enumerate()
            .for_each(|(i, &x)| inv_order[x] = i);

        let mut adjacency_list = self.directed_subgraph.to_adjacency_list();

        for u in 0..self.undirected_subgraph.n {
            for &v in self.undirected_subgraph.neighbors(u) {
                if inv_order[u] < inv_order[v] {
                    adjacency_list[u].push(v);
                }
            }
        }

        DirectedGraph::from_adjacency_list(adjacency_list)
    }
}

fn fixed_parents_from_directed_graph(g: &DirectedGraph) -> Vec<Vec<usize>> {
    let mut parents = vec![Vec::new(); g.n];

    for (u, v) in g.to_edge_list() {
        parents[v].push(u);
    }

    for p in parents.iter_mut() {
        p.sort_unstable();
        p.dedup();
    }

    parents
}

#[cfg(test)]
mod tests {
    use num_traits::ToPrimitive;
    use rand::rngs::StdRng;
    use rand::SeedableRng;
    use std::collections::HashMap;

    use crate::count;
    use crate::directed_graph::DirectedGraph;
    use crate::enumerate;
    use crate::partially_directed_graph::PartiallyDirectedGraph;
    use crate::weighted_scores::{logsumexp, LocalLogScores};

    use super::WeightedCpdagSampler;

    fn sorted_edges(d: &DirectedGraph) -> Vec<(usize, usize)> {
        let mut e = d.to_edge_list();
        e.sort_unstable();
        e
    }

    fn get_basic_graph() -> PartiallyDirectedGraph {
        PartiallyDirectedGraph::from_edge_list(
            vec![(0, 1), (1, 0), (1, 2), (2, 1), (0, 3), (2, 3)],
            4,
        )
    }

    #[test]
    fn uniform_weights_match_unweighted_count_basic_graph() {
        let g = get_basic_graph();

        let scores = LocalLogScores::with_default(g.n, g.n, 0.0);
        let sampler = WeightedCpdagSampler::init(&g, scores);

        let weighted_log_z = sampler.log_partition();
        let unweighted_count = count::count_cpdag(&g).to_f64().unwrap();

        assert!((weighted_log_z.exp() - unweighted_count).abs() < 1e-8);
    }

    #[test]
    fn two_node_weighted_partition() {
        let g = PartiallyDirectedGraph::from_edge_list(vec![(0, 1), (1, 0)], 2);

        let mut scores = LocalLogScores::new(2, 1);
        scores.set(0, vec![], 0.0);
        scores.set(1, vec![], 0.0);

        // DAG 0 -> 1 has weight 3.
        scores.set(1, vec![0], 3.0f64.ln());

        // DAG 1 -> 0 has weight 1.
        scores.set(0, vec![1], 0.0);

        let sampler = WeightedCpdagSampler::init(&g, scores);
        assert!((sampler.log_partition().exp() - 4.0).abs() < 1e-8);
    }

    #[test]
    fn two_node_weighted_sampling_is_reasonable() {
        let g = PartiallyDirectedGraph::from_edge_list(vec![(0, 1), (1, 0)], 2);

        let mut scores = LocalLogScores::new(2, 1);
        scores.set(0, vec![], 0.0);
        scores.set(1, vec![], 0.0);
        scores.set(1, vec![0], 3.0f64.ln());
        scores.set(0, vec![1], 0.0);

        let sampler = WeightedCpdagSampler::init(&g, scores);

        let mut rng = rand::thread_rng();
        let sample_size = 10_000;

        let mut counts: HashMap<Vec<(usize, usize)>, usize> = HashMap::new();

        for _ in 0..sample_size {
            let dag = sampler.sample_dag(&mut rng);
            counts
                .entry(sorted_edges(&dag))
                .and_modify(|x| *x += 1)
                .or_insert(1);
        }

        let count_0_to_1 = *counts.get(&vec![(0, 1)]).unwrap_or(&0) as f64;
        let count_1_to_0 = *counts.get(&vec![(1, 0)]).unwrap_or(&0) as f64;

        let p_0_to_1 = count_0_to_1 / sample_size as f64;
        let p_1_to_0 = count_1_to_0 / sample_size as f64;

        assert!((p_0_to_1 - 0.75).abs() < 0.04);
        assert!((p_1_to_0 - 0.25).abs() < 0.04);
    }

    fn parents_from_dag(d: &DirectedGraph) -> Vec<Vec<usize>> {
        let mut parents = vec![Vec::new(); d.n];

        for (u, v) in d.to_edge_list() {
            parents[v].push(u);
        }

        for p in parents.iter_mut() {
            p.sort_unstable();
            p.dedup();
        }

        parents
    }

    fn explicit_log_weight(d: &DirectedGraph, scores: &LocalLogScores) -> f64 {
        let parents = parents_from_dag(d);

        (0..d.n).map(|v| scores.get(v, parents[v].clone())).sum()
    }

    fn explicit_distribution(
        g: &PartiallyDirectedGraph,
        scores: &LocalLogScores,
    ) -> (f64, HashMap<Vec<(usize, usize)>, f64>) {
        let dags = enumerate::list_cpdag(g);

        let log_weights: Vec<f64> = dags
            .iter()
            .map(|dag| explicit_log_weight(dag, scores))
            .collect();

        let log_z = logsumexp(&log_weights);

        let mut probs = HashMap::new();

        for (dag, &log_w) in dags.iter().zip(log_weights.iter()) {
            let p = (log_w - log_z).exp();
            probs.insert(sorted_edges(dag), p);
        }

        (log_z, probs)
    }

    fn basic_graph_nonuniform_scores() -> LocalLogScores {
        let mut scores = LocalLogScores::with_default(4, 4, 0.0);

        // Basic CPDAG:
        //
        //   0 -- 1 -- 2
        //   0 -> 3 <- 2
        //
        // The path 0--1--2 has three valid orientations:
        //
        //   0 -> 1 -> 2
        //   0 <- 1 -> 2
        //   0 <- 1 <- 2
        //
        // The fixed parents of node 3 are always {0,2}.
        //
        // These scores make the three DAGs have weights:
        //
        //   0 -> 1 -> 2:  2 * 7  * 13 = 182
        //   0 <- 1 -> 2:  5 * 7  * 13 = 455
        //   0 <- 1 <- 2:  5 * 11 * 13 = 715
        //
        // So Z = 1352.

        scores.set(1, vec![0], 2.0f64.ln());
        scores.set(0, vec![1], 5.0f64.ln());
        scores.set(2, vec![1], 7.0f64.ln());
        scores.set(1, vec![2], 11.0f64.ln());
        scores.set(3, vec![0, 2], 13.0f64.ln());

        scores
    }

    #[test]
    fn basic_graph_weighted_partition_matches_enumeration() {
        let g = get_basic_graph();
        let scores = basic_graph_nonuniform_scores();

        let (explicit_log_z, explicit_probs) = explicit_distribution(&g, &scores);

        assert_eq!(explicit_probs.len(), 3);
        assert!((explicit_log_z.exp() - 1352.0).abs() < 1e-8);

        let sampler = WeightedCpdagSampler::init(&g, scores);

        assert!(
            (sampler.log_partition() - explicit_log_z).abs() < 1e-10,
            "weighted sampler log Z = {}, explicit log Z = {}",
            sampler.log_partition(),
            explicit_log_z
        );
    }

    #[test]
    fn basic_graph_weighted_sampling_matches_enumeration() {
        let g = get_basic_graph();
        let scores = basic_graph_nonuniform_scores();

        let (_explicit_log_z, expected_probs) = explicit_distribution(&g, &scores);

        let sampler = WeightedCpdagSampler::init(&g, scores);

        let mut rng = StdRng::seed_from_u64(12345);
        let sample_size = 20_000usize;

        let mut counts: HashMap<Vec<(usize, usize)>, usize> = HashMap::new();

        for _ in 0..sample_size {
            let dag = sampler.sample_dag(&mut rng);
            counts
                .entry(sorted_edges(&dag))
                .and_modify(|x| *x += 1)
                .or_insert(1);
        }

        assert_eq!(
            counts.len(),
            expected_probs.len(),
            "sampler did not produce exactly the enumerated DAG support"
        );

        for (dag_edges, expected_p) in expected_probs {
            let empirical_p = *counts.get(&dag_edges).unwrap_or(&0) as f64 / sample_size as f64;

            assert!(
                (empirical_p - expected_p).abs() < 0.035,
                "DAG {:?}: empirical probability {}, expected probability {}",
                dag_edges,
                empirical_p,
                expected_p
            );
        }
    }
}
