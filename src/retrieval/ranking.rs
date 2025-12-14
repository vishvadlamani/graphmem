use crate::types::node::MemoryNode;
use std::collections::{HashMap, HashSet};
use std::time::{Duration, SystemTime};

/// Ranking algorithms for combining relevance signals.
///
/// Combines multiple signals into a single relevance score:
///
/// - Semantic similarity
/// - Importance score
/// - Recency
/// - Access frequency
/// - Graph centrality (through the provided signals if applicable)
///
/// All weights and scoring formulas are deterministic and normalized to the \[0.0, 1.0\] range
/// where possible. The main entry points are:
///
/// - [`Ranking::rank_nodes`] for ranking individual `MemoryNode` instances with similarity values
/// - [`Ranking::calculate_score`] for computing a combined score for a single node
/// - [`Ranking::reciprocal_rank_fusion`] for combining multiple ranked lists
/// - [`Ranking::diversify`] for applying MMR\-based diversification over ranked results
///
/// The struct exposes configurable weights for each relevance component while preserving
/// the same default values as in the original design.
pub struct Ranking {
    /// Weight for semantic similarity in the combined score.
    ///
    /// Expected similarity input range: \[0.0, 1.0\].
    pub similarity_weight: f64,
    /// Weight for importance score in the combined score.
    ///
    /// Importance is expected to be in a 0\-10 range and is normalized to \[0.0, 1.0\].
    pub importance_weight: f64,
    /// Weight for recency in the combined score.
    ///
    /// Recency is computed using an exponential decay function over hours since last access.
    pub recency_weight: f64,
    /// Weight for access frequency in the combined score.
    ///
    /// Frequency is computed with a logarithmic saturation curve.
    pub frequency_weight: f64,
}

impl Default for Ranking {
    /// Creates a new [`Ranking`] instance with default weights.
    ///
    /// Defaults:
    ///
    /// - `similarity_weight` \= 0\.4
    /// - `importance_weight` \= 0\.3
    /// - `recency_weight` \= 0\.15
    /// - `frequency_weight` \= 0\.15
    fn default() -> Self {
        Self {
            similarity_weight: 0.4,
            importance_weight: 0.3,
            recency_weight: 0.15,
            frequency_weight: 0.15,
        }
    }
}

impl Ranking {
    /// Initialize ranking with explicit weights.
    ///
    /// # Parameters
    ///
    /// * `similarity_weight` \- Weight for semantic similarity component.
    /// * `importance_weight` \- Weight for importance score component.
    /// * `recency_weight` \- Weight for recency component.
    /// * `frequency_weight` \- Weight for access frequency component.
    ///
    /// # Returns
    ///
    /// A new [`Ranking`] instance configured with the provided weights.
    pub fn new(
        similarity_weight: f64,
        importance_weight: f64,
        recency_weight: f64,
        frequency_weight: f64,
    ) -> Self {
        Self {
            similarity_weight,
            importance_weight,
            recency_weight,
            frequency_weight,
        }
    }

    /// Rank nodes by combining multiple signals into a single score.
    ///
    /// This method:
    /// 1. Computes a combined score for each `(MemoryNode, similarity)` pair using
    ///    [`Ranking::calculate_score`].
    /// 2. Sorts the resulting list in descending order of the combined score.
    ///
    /// # Parameters
    ///
    /// * `nodes_with_similarity` \- A vector of `(MemoryNode, similarity)` tuples, where
    ///   the similarity is expected to be in the \[0.0, 1.0\] range.
    /// * `current_time` \- Optional current time for recency calculation. If `None`,
    ///   the current system time is used.
    ///
    /// # Returns
    ///
    /// A vector of `(MemoryNode, combined_score)` tuples sorted by `combined_score`
    /// in descending order.
    pub fn rank_nodes(
        &self,
        nodes_with_similarity: Vec<(MemoryNode, f64)>,
        current_time: Option<SystemTime>,
    ) -> Vec<(MemoryNode, f64)> {
        let current_time = current_time.unwrap_or_else(SystemTime::now);

        let mut scored: Vec<(MemoryNode, f64)> = nodes_with_similarity
            .into_iter()
            .map(|(node, similarity)| {
                let combined = self.calculate_score(&node, similarity, Some(current_time));
                (node, combined)
            })
            .collect();

        scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        scored
    }

    /// Calculate the combined relevance score for a single node.
    ///
    /// The combined score is computed as a weighted sum of:
    ///
    /// - Semantic similarity
    /// - Importance (normalized from 0\-10 to 0\-1)
    /// - Recency (exponential decay based on last access time)
    /// - Frequency (logarithmic saturation based on access count)
    ///
    /// The resulting score is then clamped to the \[0.0, 1.0\] range.
    ///
    /// # Parameters
    ///
    /// * `node` \- Reference to the [`MemoryNode`] to score.
    /// * `similarity` \- Semantic similarity score in the \[0.0, 1.0\] range.
    /// * `current_time` \- Optional current time for recency calculation. If `None`,
    ///   the current system time is used.
    ///
    /// # Returns
    ///
    /// The combined relevance score as an `f64` in the \[0.0, 1.0\] range.
    pub fn calculate_score(
        &self,
        node: &MemoryNode,
        similarity: f64,
        current_time: Option<SystemTime>,
    ) -> f64 {
        let current_time = current_time.unwrap_or_else(SystemTime::now);

        // Normalize importance (0-10 -> 0-1)
        let importance = (node.importance.value() as f64) / 10.0;

        // Calculate recency (0-1)
        let recency = self._recency_score(node.accessed_at.into(), current_time, 168.0);

        // Safely convert `i64` access_count -> `i32` for _frequency_score
        let access_count_i32 = node.access_count.clamp(i32::MIN as i64, i32::MAX as i64) as i32;

        // Calculate frequency (0-1)
        let frequency = self._frequency_score(access_count_i32, 50);

        // Weighted combination
        let score = self.similarity_weight * similarity
            + self.importance_weight * importance
            + self.recency_weight * recency
            + self.frequency_weight * frequency;

        score.clamp(0.0, 1.0)
    }

    /// Calculate recency score using an exponential decay function.
    ///
    /// The score decays over time according to the formula:
    ///
    /// ```text
    /// score = exp(-0.693 * hours / half_life_hours)
    /// ```
    ///
    /// where:
    ///
    /// - `hours` is the time difference between `current_time` and `accessed_at`
    ///   expressed in hours.
    /// - `half_life_hours` controls how quickly the score decays (default: 168\.0 hours, i.e. 1 week).
    ///
    /// A recently accessed node will have a score close to 1\.0, and the score
    /// decreases as more time passes.
    ///
    /// # Parameters
    ///
    /// * `accessed_at` \- The last access time of the node.
    /// * `current_time` \- The reference time used to compute elapsed time.
    /// * `half_life_hours` \- The half\-life in hours controlling the decay rate.
    ///
    /// # Returns
    ///
    /// A recency score in the \[0.0, 1.0\] range.
    pub fn _recency_score(
        &self,
        accessed_at: SystemTime,
        current_time: SystemTime,
        half_life_hours: f64,
    ) -> f64 {
        let duration: Duration = current_time
            .duration_since(accessed_at)
            .unwrap_or_else(|_| Duration::from_secs(0));

        let hours = duration.as_secs_f64() / 3600.0;
        (-0.693_f64 * hours / half_life_hours).exp()
    }

    /// Calculate frequency score with saturation using a logarithmic curve.
    ///
    /// The score is computed using:
    ///
    /// ```text
    /// score = min(1.0, log(1 + count) / log(1 + saturation))
    /// ```
    ///
    /// where:
    ///
    /// - `count` is the access count.
    /// - `saturation` defines the access count at which the score approaches 1\.0.
    ///
    /// This ensures that early increases in access count have a strong effect
    /// on the score, while very high counts saturate towards 1\.0 and have
    /// diminishing additional impact.
    ///
    /// # Parameters
    ///
    /// * `access_count` \- The total number of times the node has been accessed.
    /// * `saturation` \- The saturation point controlling the score curve.
    ///
    /// # Returns
    ///
    /// A frequency score in the \[0.0, 1.0\] range. Returns 0\.0 when `access_count` is
    /// less than or equal to 0\.
    pub fn _frequency_score(&self, access_count: i32, saturation: i32) -> f64 {
        if access_count <= 0 {
            return 0.0;
        }

        let count = access_count as f64;
        let sat = saturation as f64;

        let numerator = (1.0 + count).ln();
        let denominator = (1.0 + sat).ln();
        (numerator / denominator).min(1.0)
    }

    /// Combine multiple rankings using Reciprocal Rank Fusion (RRF).
    ///
    /// This method fuses several ranked lists of nodes into a single ranking using
    /// the RRF formula:
    ///
    /// ```text
    /// RRF(d) = Σ_{i} 1 / (k + rank_i(d))
    /// ```
    ///
    /// where:
    ///
    /// - `d` is a document (node).
    /// - `rank_i(d)` is the 1\-based rank of `d` in the `i`\-th ranking.
    /// - `k` is a smoothing constant that controls how much lower ranks contribute.
    ///
    /// Nodes that consistently appear near the top across rankings receive higher
    /// fused scores.
    ///
    /// # Parameters
    ///
    /// * `rankings` \- A vector of ranked result lists, where each inner list is a
    ///   vector of `(MemoryNode, score)` tuples ordered from most to least relevant.
    ///   The scores in these lists are not used directly for fusion; only the ranks
    ///   (positions) are used.
    /// * `k` \- The RRF smoothing constant (default behavior should use 60 in callers).
    ///
    /// # Returns
    ///
    /// A fused ranking as a vector of `(MemoryNode, fused_score)` tuples, sorted
    /// by `fused_score` in descending order.
    pub fn reciprocal_rank_fusion(
        &self,
        rankings: Vec<Vec<(MemoryNode, f64)>>,
        k: usize,
    ) -> Vec<(MemoryNode, f64)> {
        #[derive(Clone)]
        struct ScoreEntry {
            node: MemoryNode,
            score: f64,
        }

        let mut scores: HashMap<String, ScoreEntry> = HashMap::new();

        for ranking in rankings {
            for (rank, (node, _)) in ranking.into_iter().enumerate() {
                let key = node.id.clone();
                let entry = scores.entry(key).or_insert(ScoreEntry {
                    node: node.clone(),
                    score: 0.0,
                });
                entry.score += 1.0 / ((k + rank + 1) as f64);
            }
        }

        let mut result: Vec<(MemoryNode, f64)> =
            scores.into_values().map(|s| (s.node, s.score)).collect();

        result.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        result
    }

    /// Diversify ranked results using Maximal Marginal Relevance (MMR).
    ///
    /// This method selects a subset of the most relevant results while promoting
    /// diversity among them. It operates on an already ranked list and re\-orders
    /// the top `top_k` items to balance relevance and dissimilarity.
    ///
    /// The MMR score for a candidate node is computed as:
    ///
    /// ```text
    /// mmr = (1 - diversity_weight) * relevance - diversity_weight * max_sim
    /// ```
    ///
    /// where:
    ///
    /// - `relevance` is the original ranking score of the node.
    /// - `max_sim` is the maximum similarity between the candidate and any of the
    ///   already selected nodes (computed via [`Ranking::_entity_similarity`]).
    /// - `diversity_weight` controls the tradeoff between relevance and diversity.
    ///
    /// Higher `diversity_weight` values emphasize diversity more strongly.
    ///
    /// # Parameters
    ///
    /// * `results` \- A vector of `(MemoryNode, score)` tuples, sorted in descending
    ///   order of `score` (relevance).
    /// * `diversity_weight` \- Weight in \[0.0, 1.0\] controlling the balance between
    ///   relevance and diversity in MMR scoring.
    /// * `top_k` \- The maximum number of diversified results to return.
    ///
    /// # Returns
    ///
    /// A vector of diversified `(MemoryNode, score)` tuples. If `results.len() <= top_k`,
    /// the original `results` are returned unchanged.
    pub fn diversify(
        &self,
        results: Vec<(MemoryNode, f64)>,
        diversity_weight: f64,
        top_k: usize,
    ) -> Vec<(MemoryNode, f64)> {
        if results.len() <= top_k {
            return results;
        }

        let mut selected: Vec<(MemoryNode, f64)> = Vec::new();
        let mut candidates: Vec<(MemoryNode, f64)> = results;

        // Select first result (most relevant)
        if !candidates.is_empty() {
            let first = candidates.remove(0);
            selected.push(first);
        }

        while selected.len() < top_k && !candidates.is_empty() {
            let mut best_idx: usize = 0;
            let mut best_score: f64 = f64::NEG_INFINITY;

            for (i, (node, relevance)) in candidates.iter().enumerate() {
                // Calculate max similarity to already selected
                let mut max_sim: f64 = 0.0;
                for (sel_node, _) in &selected {
                    let sim = self._entity_similarity(node, sel_node);
                    if sim > max_sim {
                        max_sim = sim;
                    }
                }

                // MMR score
                let mmr = (1.0 - diversity_weight) * *relevance - diversity_weight * max_sim;

                if mmr > best_score {
                    best_score = mmr;
                    best_idx = i;
                }
            }

            let chosen = candidates.remove(best_idx);
            selected.push(chosen);
        }

        selected
    }

    /// Calculate similarity between two nodes for diversification.
    ///
    /// The similarity is computed from two components:
    ///
    /// 1. **Type similarity**: 1\.0 if both nodes have the same `entity_type`,
    ///    otherwise 0\.0.
    /// 2. **Alias overlap**: Jaccard similarity between the alias sets:
    ///
    ///    ```text
    ///    alias_overlap = |aliases_a ∩ aliases_b| / max(|aliases_a ∪ aliases_b|, 1)
    ///    ```
    ///
    /// The final similarity is the average of these two components:
    ///
    /// ```text
    /// similarity = 0.5 * type_sim + 0.5 * alias_overlap
    /// ```
    ///
    /// This yields a value in the \[0.0, 1.0\] range, where higher values indicate
    /// stronger similarity between the two `MemoryNode` instances for diversification
    /// purposes.
    ///
    /// # Parameters
    ///
    /// * `a` \- Reference to the first [`MemoryNode`].
    /// * `b` \- Reference to the second [`MemoryNode`].
    ///
    /// # Returns
    ///
    /// A similarity score in the \[0.0, 1.0\] range reflecting both type and alias
    /// overlap between the nodes.
    pub fn _entity_similarity(&self, a: &MemoryNode, b: &MemoryNode) -> f64 {
        // Type similarity
        let type_sim = if a.entity_type == b.entity_type {
            1.0
        } else {
            0.0
        };

        // Alias overlap (Jaccard similarity)
        let aliases_a: &HashSet<String> = &a.aliases;
        let aliases_b: &HashSet<String> = &b.aliases;

        let intersection_size = aliases_a.intersection(aliases_b).count() as f64;
        let union_size = aliases_a.union(aliases_b).count() as f64;

        let alias_overlap = if union_size > 0.0 {
            intersection_size / union_size
        } else {
            0.0
        };

        0.5 * type_sim + 0.5 * alias_overlap
    }
}
