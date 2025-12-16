use crate::types::edge::MemoryEdge;
use crate::types::memory::MemoryImportance;
use crate::types::node::MemoryNode;
use std::time::SystemTime;

/// Core importance scoring logic for memory elements.
///
/// This scorer combines multiple factors into a single importance value:
///
/// * Temporal recency of access
/// * Access frequency with diminishing returns
/// * Graph\-based centrality (PageRank or a degree\-based fallback)
/// * User\-provided importance level
///
/// The main scoring formula is:
///
/// `ρ(e) = w1·f1(e) + w2·f2(e) + w3·f3(e) + w4·f4(e)`
///
/// where:
///
/// * `f1` is the temporal recency score
/// * `f2` is the access frequency score
/// * `f3` is the PageRank centrality score
/// * `f4` is the user or explicit importance score
///
/// All intermediate factor scores are in the \[0\.0, 1\.0\] range,
/// and the final importance score is scaled to a \[0\.0, 10\.0\] range.
///
/// PageRank scores are cached and reused while the cache is valid.
pub struct ImportanceScorer {
    /// Weight for the temporal recency score (`w1`).
    pub recency_weight: f64,
    /// Weight for the access frequency score (`w2`).
    pub frequency_weight: f64,
    /// Weight for the PageRank centrality score (`w3`).
    pub pagerank_weight: f64,
    /// Weight for the user or explicit importance score (`w4`).
    pub user_weight: f64,
    /// Damping factor used in the PageRank computation.
    pub pagerank_damping: f64,

    /// Cache for normalized PageRank scores keyed by node identifier.
    pagerank_cache: std::collections::HashMap<String, f64>,
    /// Timestamp of the last PageRank cache update.
    pagerank_cache_time: Option<std::time::SystemTime>,
    /// Time\-to\-live for the PageRank cache, in seconds.
    pagerank_cache_ttl: f64,
}

impl Default for ImportanceScorer {
    /// Construct a scorer with default weight configuration and cache settings.
    ///
    /// Default weights:
    ///
    /// * `recency_weight = 0.3`
    /// * `frequency_weight = 0.3`
    /// * `pagerank_weight = 0.2`
    /// * `user_weight = 0.2`
    /// * `pagerank_damping = 0.85`
    ///
    /// The PageRank cache time\-to\-live is set to 300 seconds.
    fn default() -> Self {
        Self {
            recency_weight: 0.3,
            frequency_weight: 0.3,
            pagerank_weight: 0.2,
            user_weight: 0.2,
            pagerank_damping: 0.85,
            pagerank_cache: std::collections::HashMap::new(),
            pagerank_cache_time: None,
            pagerank_cache_ttl: 300.0,
        }
    }
}

impl ImportanceScorer {
    /// Create a new scorer with explicit configuration.
    ///
    /// All parameters correspond directly to the scoring weights and PageRank damping:
    ///
    /// * `recency_weight` defines the contribution of temporal recency
    /// * `frequency_weight` defines the contribution of access frequency
    /// * `pagerank_weight` defines the contribution of PageRank centrality
    /// * `user_weight` defines the contribution of user importance
    /// * `pagerank_damping` is the PageRank damping factor
    pub fn new(
        recency_weight: f64,
        frequency_weight: f64,
        pagerank_weight: f64,
        user_weight: f64,
        pagerank_damping: f64,
    ) -> Self {
        Self {
            recency_weight,
            frequency_weight,
            pagerank_weight,
            user_weight,
            pagerank_damping,
            pagerank_cache: std::collections::HashMap::new(),
            pagerank_cache_time: None,
            pagerank_cache_ttl: 300.0,
        }
    }

    /// Calculate the importance score for a node.
    ///
    /// The score is computed as a weighted combination of:
    ///
    /// * Temporal recency of last access
    /// * Access frequency
    /// * PageRank centrality in the memory graph
    /// * User or explicit importance associated with the node
    ///
    /// The result is clamped to the \[0\.0, 10\.0\] range.
    ///
    /// * `node` is the node being scored
    /// * `all_edges` is the complete list of edges in the memory graph
    /// * `all_nodes` is the complete list of nodes in the memory graph
    /// * `current_time` is the reference time for recency calculations
    pub fn score_node(
        &mut self,
        node: &MemoryNode,
        all_edges: &[MemoryEdge],
        all_nodes: &[MemoryNode],
        current_time: Option<SystemTime>,
    ) -> f64 {
        let current_time = current_time.unwrap_or_else(SystemTime::now);

        // 1\. Convert `DateTime<Utc>` to `SystemTime`
        let accessed_at_sys: SystemTime = node.accessed_at.into();
        let f1_recency = self.recency_score(accessed_at_sys, current_time, None);

        // 2\. Cast `i64` to `i32`
        let f2_frequency = self.frequency_score(node.access_count as i32, None);

        let f3_pagerank = self.pagerank_score(&node.id, all_nodes, all_edges);

        // 3\. Use method on `MemoryImportance` instead of `.value`
        let f4_user = node.importance.value() as f64 / 10.0;

        let score = self.recency_weight * f1_recency
            + self.frequency_weight * f2_frequency
            + self.pagerank_weight * f3_pagerank
            + self.user_weight * f4_user;

        score.mul_add(10.0, 0.0).clamp(0.0, 10.0)
    }

    /// Compute the temporal recency score using exponential decay.
    ///
    /// This function measures how recently a memory was accessed.
    /// More recent accesses receive higher scores.
    ///
    /// The score is defined as:
    ///
    /// `exp(-0.693 * age_days / half_life_days)`
    ///
    /// where `age_days` is the age of the memory in days, and
    /// `half_life_days` controls how quickly the score decays over time.
    ///
    /// The output is always in the \[0\.0, 1\.0\] range.
    pub fn recency_score(
        &self,
        accessed_at: SystemTime,
        current_time: SystemTime,
        half_life_days: Option<f64>,
    ) -> f64 {
        let half_life_days = half_life_days.unwrap_or(30.0);
        let age = current_time
            .duration_since(accessed_at)
            .unwrap_or_else(|_| std::time::Duration::from_secs(0));
        let age_days = age.as_secs_f64() / 86_400.0;
        (-0.693_f64 * age_days / half_life_days).exp()
    }

    /// Compute the frequency score with diminishing returns.
    ///
    /// Higher access counts increase the score, but the effect
    /// saturates as the count approaches the saturation point.
    ///
    /// The score is defined as:
    ///
    /// `min(1.0, log(1 + count) / log(1 + saturation_point))`
    ///
    /// * `access_count` is the number of times the memory has been accessed
    /// * `saturation_point` is the count at which the score reaches 1\.0
    ///
    /// The output is always in the \[0\.0, 1\.0\] range.
    pub fn frequency_score(&self, access_count: i32, saturation_point: Option<i32>) -> f64 {
        let saturation_point = saturation_point.unwrap_or(100);
        if access_count <= 0 {
            return 0.0;
        }
        let count = access_count as f64;
        let sat = saturation_point as f64;
        let num = (1.0 + count).ln();
        let den = (1.0 + sat).ln();
        (num / den).min(1.0)
    }

    /// Compute the PageRank centrality score for a node.
    ///
    /// This method uses the full graph structure defined by the given nodes and edges.
    /// PageRank scores are normalized so that the highest score maps to 1\.0,
    /// and all others are scaled proportionally.
    ///
    /// When a cached PageRank result is available and still valid,
    /// the cached score is returned directly.
    ///
    /// If PageRank cannot be computed, a connectivity\-based fallback is used.
    ///
    /// The output is always in the \[0\.0, 1\.0\] range.
    pub fn pagerank_score(
        &mut self,
        node_id: &str,
        all_nodes: &[MemoryNode],
        all_edges: &[MemoryEdge],
    ) -> f64 {
        let now = std::time::SystemTime::now();

        if !self.pagerank_cache.is_empty() {
            if let Some(cache_time) = self.pagerank_cache_time {
                if now
                    .duration_since(cache_time)
                    .map(|d| d.as_secs_f64())
                    .unwrap_or(f64::INFINITY)
                    < self.pagerank_cache_ttl
                {
                    if let Some(score) = self.pagerank_cache.get(node_id) {
                        return *score;
                    }
                }
            }
        }

        let result = self.compute_pagerank(all_nodes, all_edges);
        match result {
            Some(normalized_scores) => {
                self.pagerank_cache = normalized_scores;
                self.pagerank_cache_time = Some(now);
                *self.pagerank_cache.get(node_id).unwrap_or(&0.0)
            }
            None => self.connectivity_score(node_id, all_edges, 50),
        }
    }

    /// Internal helper to compute normalized PageRank scores for all nodes.
    ///
    /// This method constructs a directed weighted graph using the provided
    /// nodes and edges and runs an iterative PageRank computation with
    /// the configured damping factor.
    ///
    /// When successful, it returns a mapping from node identifier to
    /// normalized PageRank score in the \[0\.0, 1\.0\] range.
    fn compute_pagerank(
        &self,
        all_nodes: &[MemoryNode],
        all_edges: &[MemoryEdge],
    ) -> Option<std::collections::HashMap<String, f64>> {
        use std::collections::HashMap;

        if all_nodes.is_empty() {
            return None;
        }

        let mut outgoing: HashMap<String, Vec<(&str, f64)>> = HashMap::new();
        let mut all_ids: Vec<String> = Vec::new();

        for node in all_nodes {
            all_ids.push(node.id.clone());
            outgoing.entry(node.id.clone()).or_default();
        }

        for edge in all_edges {
            let weight = edge.weight * edge.confidence;
            outgoing
                .entry(edge.source_id.clone())
                .or_default()
                .push((&edge.target_id, weight));
        }

        let n = all_ids.len() as f64;
        let base = (1.0 - self.pagerank_damping) / n;

        let mut pr: HashMap<String, f64> = HashMap::new();
        for id in &all_ids {
            pr.insert(id.clone(), 1.0 / n);
        }

        let max_iter = 100;
        let tol = 1e-6;

        for _ in 0..max_iter {
            let mut new_pr: HashMap<String, f64> = HashMap::new();
            for id in &all_ids {
                new_pr.insert(id.clone(), base);
            }

            for (src, neighbors) in &outgoing {
                let src_rank = *pr.get(src).unwrap_or(&0.0);
                let total_weight: f64 = neighbors.iter().map(|(_, w)| *w).sum();
                if total_weight > 0.0 {
                    for (tgt, w) in neighbors {
                        let contrib = self.pagerank_damping * src_rank * (*w / total_weight);
                        if let Some(entry) = new_pr.get_mut(*tgt) {
                            *entry += contrib;
                        }
                    }
                } else {
                    let contrib = self.pagerank_damping * src_rank / n;
                    for id in &all_ids {
                        if let Some(entry) = new_pr.get_mut(id) {
                            *entry += contrib;
                        }
                    }
                }
            }

            let mut diff = 0.0;
            for id in &all_ids {
                let old_val = pr.get(id).copied().unwrap_or(0.0);
                let new_val = new_pr.get(id).copied().unwrap_or(0.0);
                diff += (old_val - new_val).abs();
            }

            pr = new_pr;
            if diff < tol {
                break;
            }
        }

        let max_pr = pr
            .values()
            .copied()
            .fold(0.0_f64, |a, v| if v > a { v } else { a });

        let mut normalized = HashMap::new();
        if max_pr > 0.0 {
            for (k, v) in pr {
                normalized.insert(k, v / max_pr);
            }
        } else {
            normalized = pr;
        }

        Some(normalized)
    }

    /// Compute a connectivity\-based fallback score for a node.
    ///
    /// This method counts how many edges are attached to the node
    /// and converts that number into a score using logarithmic scaling
    /// with a saturation point.
    ///
    /// The score is defined as:
    ///
    /// `min(1.0, log(1 + connection_count) / log(1 + max_connections))`
    ///
    /// * `node_id` is the identifier of the node
    /// * `edges` is the list of all edges
    /// * `max_connections` is the saturation point for connection count
    ///
    /// The output is always in the \[0\.0, 1\.0\] range.
    pub fn connectivity_score(
        &self,
        node_id: &str,
        edges: &[MemoryEdge],
        max_connections: i32,
    ) -> f64 {
        let mut connection_count = 0_i32;
        for e in edges {
            if e.source_id == node_id || e.target_id == node_id {
                connection_count += 1;
            }
        }

        if connection_count <= 0 {
            return 0.0;
        }

        let count = connection_count as f64;
        let max_conn = max_connections as f64;
        let num = (1.0 + count).ln();
        let den = (1.0 + max_conn).ln();
        (num / den).min(1.0)
    }

    /// Compute the importance score for an edge.
    ///
    /// The score combines:
    ///
    /// * Edge recency
    /// * Edge access frequency
    /// * Edge weight (strength)
    /// * Edge confidence
    /// * Importance of the source and target nodes
    ///
    /// The final score is scaled to the \[0\.0, 10\.0\] range.
    ///
    /// * `edge` is the edge being scored
    /// * `source_node` is the source node of the edge, if available
    /// * `target_node` is the target node of the edge, if available
    /// * `current_time` is the reference time for recency calculations
    pub fn score_edge(
        &self,
        edge: &MemoryEdge,
        source_node: Option<&MemoryNode>,
        target_node: Option<&MemoryNode>,
        current_time: Option<SystemTime>,
    ) -> f64 {
        let current_time = current_time.unwrap_or_else(SystemTime::now);

        // 1\. Convert `DateTime<Utc>` to `SystemTime`
        let accessed_at_sys: SystemTime = edge.accessed_at.into();
        let recency = self.recency_score(accessed_at_sys, current_time, None);

        // 2\. Cast `i64` to `i32`
        let frequency = self.frequency_score(edge.access_count as i32, None);

        let weight_factor = (edge.weight / 5.0).min(1.0);
        let confidence_factor = edge.confidence;

        let mut node_factor = 0.5_f64;
        if let (Some(src), Some(tgt)) = (source_node, target_node) {
            // 3\. Use method on `MemoryImportance`
            let src_imp = src.importance.value() as f64 / 10.0;
            let tgt_imp = tgt.importance.value() as f64 / 10.0;
            node_factor = (src_imp + tgt_imp) / 2.0;
        }

        let score = 0.25 * recency
            + 0.2 * frequency
            + 0.2 * weight_factor
            + 0.15 * confidence_factor
            + 0.2 * node_factor;

        score.mul_add(10.0, 0.0).clamp(0.0, 10.0)
    }

    /// Update and return the new importance level for a node.
    ///
    /// This method computes the node importance score, then
    /// converts it into a `MemoryImportance` classification.
    ///
    /// * `node` is the node whose importance should be updated
    /// * `all_edges` is the complete set of edges for scoring
    /// * `all_nodes` is the complete set of nodes for PageRank
    pub fn update_importance(
        &mut self,
        node: &MemoryNode,
        all_edges: &[MemoryEdge],
        all_nodes: &[MemoryNode],
    ) -> MemoryImportance {
        let score = self.score_node(node, all_edges, all_nodes, None);
        MemoryImportance::from_score(score)
    }

    /// Clear all cached PageRank scores.
    ///
    /// This method invalidates the PageRank cache so that
    /// the next PageRank\-based request triggers a full recomputation.
    pub fn clear_cache(&mut self) {
        self.pagerank_cache.clear();
        self.pagerank_cache_time = None;
    }
}
