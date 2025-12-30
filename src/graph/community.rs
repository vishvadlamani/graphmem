// src/graph/community.rs

use serde_json::{Map as JsonMap, Value as JsonValue};
use std::collections::{HashMap, HashSet, VecDeque};

use crate::adapters::llm::LLMAdapter;
use crate::types::{
    cluster::MemoryCluster, edge::MemoryEdge, enums::MemoryImportance, node::MemoryNode,
};

/// Community Detection \- Graph clustering algorithms.
///
/// Rust translation of `graphmem_core/graph/community.py`.
///
/// Uses a simple in\-memory undirected graph representation to approximate
/// the behavior of the Python implementation (which uses NetworkX).
///
/// Algorithms:
/// \- `greedy_modularity` (default): approximated via connected components
/// \- `louvain`: falls back to the same behavior
/// \- `label_propagation`: falls back to the same behavior
pub struct CommunityDetector<'a> {
    /// Optional LLM adapter for summary generation.
    pub llm_adapter: Option<&'a mut dyn LLMAdapter>,
    /// Maximum entities per cluster.
    pub max_cluster_size: usize,
    /// Minimum entities per cluster.
    pub min_cluster_size: usize,
    /// Community detection algorithm name.
    pub algorithm: String,
}

impl<'a> CommunityDetector<'a> {
    /// Initialize community detector.
    ///
    /// * `llm_adapter` \- Optional LLM for summary generation
    /// * `max_cluster_size` \- Maximum entities per cluster
    /// * `min_cluster_size` \- Minimum entities per cluster
    /// * `algorithm` \- Community detection algorithm name
    pub fn new(
        llm_adapter: Option<&'a mut dyn LLMAdapter>,
        max_cluster_size: usize,
        min_cluster_size: usize,
        algorithm: String,
    ) -> Self {
        Self {
            llm_adapter,
            max_cluster_size,
            min_cluster_size,
            algorithm,
        }
    }

    /// Detect communities in the graph.
    ///
    /// * `nodes` \- List of nodes
    /// * `edges` \- List of edges
    /// * `memory_id` \- Parent memory ID
    ///
    /// Returns:
    ///   List of detected communities with summaries.
    pub async fn detect(
        &mut self,
        nodes: &[MemoryNode],
        edges: &[MemoryEdge],
        memory_id: &str,
    ) -> Vec<MemoryCluster> {
        if nodes.is_empty() {
            return Vec::new();
        }

        // Build simple undirected graph: adjacency list keyed by node id.
        let mut node_by_id: HashMap<String, &MemoryNode> = HashMap::new();
        for node in nodes {
            node_by_id.insert(node.id.clone(), node);
        }

        let mut adj: HashMap<String, HashSet<String>> = HashMap::new();
        for edge in edges {
            if node_by_id.contains_key(&edge.source_id) && node_by_id.contains_key(&edge.target_id)
            {
                adj.entry(edge.source_id.clone())
                    .or_default()
                    .insert(edge.target_id.clone());
                adj.entry(edge.target_id.clone())
                    .or_default()
                    .insert(edge.source_id.clone());
            }
        }

        if node_by_id.is_empty() {
            return Vec::new();
        }

        // Detect communities (approximate NetworkX\-based implementation).
        let communities = self.detect_communities(&node_by_id, &adj);

        if communities.is_empty() {
            return Vec::new();
        }

        // Build clusters.
        let mut clusters = Vec::new();

        for (i, community) in communities.into_iter().enumerate() {
            if community.len() < self.min_cluster_size {
                continue;
            }

            let mut community_nodes: Vec<&MemoryNode> = Vec::new();
            for nid in &community {
                if let Some(node) = node_by_id.get(nid) {
                    community_nodes.push(*node);
                }
            }
            if community_nodes.is_empty() {
                continue;
            }

            let mut community_edges: Vec<&MemoryEdge> = Vec::new();
            for edge in edges {
                if community.contains(&edge.source_id) && community.contains(&edge.target_id) {
                    community_edges.push(edge);
                }
            }

            let summary = self
                .generate_summary(&community_nodes, &community_edges)
                .await;

            let coherence = self.calculate_coherence(&community, &adj);
            let density = self.calculate_density(&community, &adj);

            let importance = community_nodes
                .iter()
                .map(|n| n.importance)
                .max_by_key(|imp| imp as *const _ as usize)
                .unwrap_or(MemoryImportance::MEDIUM);

            let entities: Vec<String> = community_nodes.iter().map(|n| n.name.clone()).collect();

            let edges_ids: Vec<String> = community_edges.iter().map(|e| e.id.clone()).collect();

            let mut metadata: JsonMap<String, JsonValue> = JsonMap::new();

            metadata.insert("algorithm".to_string(), self.algorithm.clone().into());
            metadata.insert(
                "node_count".to_string(),
                JsonValue::from(entities.len() as i64),
            );
            metadata.insert(
                "edge_count".to_string(),
                JsonValue::from(edges_ids.len() as i64),
            );

            let cluster = MemoryCluster::new(
                i as i32,
                summary,
                entities,
                edges_ids,
                importance,
                coherence,
                density,
                Some(memory_id.to_string()),
                Some(metadata),
            );

            clusters.push(cluster);
        }

        clusters
    }

    /// Run community detection algorithm.
    ///
    /// This approximates the Python behavior:
    /// \- Single node: one community
    /// \- No edges: each node is its own community
    /// \- Otherwise: connected components, with splitting of large communities.
    fn detect_communities(
        &self,
        node_by_id: &HashMap<String, &MemoryNode>,
        adj: &HashMap<String, HashSet<String>>,
    ) -> Vec<HashSet<String>> {
        let node_count = node_by_id.len();
        if node_count == 0 {
            return Vec::new();
        }

        if node_count == 1 {
            let only_id = node_by_id.keys().next().cloned().unwrap();
            return vec![HashSet::from([only_id])];
        }

        let edge_count: usize = adj.values().map(|s| s.len()).sum::<usize>() / 2;
        if edge_count == 0 {
            return node_by_id
                .keys()
                .cloned()
                .map(|id| HashSet::from([id]))
                .collect();
        }

        // Approximate algorithms via connected components (BFS).
        let mut visited: HashSet<String> = HashSet::new();
        let mut components: Vec<HashSet<String>> = Vec::new();

        for node_id in node_by_id.keys() {
            if visited.contains(node_id) {
                continue;
            }

            let mut component: HashSet<String> = HashSet::new();
            let mut queue: VecDeque<String> = VecDeque::new();
            queue.push_back(node_id.clone());

            while let Some(current) = queue.pop_front() {
                if !visited.insert(current.clone()) {
                    continue;
                }
                component.insert(current.clone());

                if let Some(neighbors) = adj.get(&current) {
                    for neighbor in neighbors {
                        if !visited.contains(neighbor) {
                            queue.push_back(neighbor.clone());
                        }
                    }
                }
            }

            components.push(component);
        }

        // Split large communities to respect `max_cluster_size`.
        let mut result = Vec::new();
        for community in components {
            if community.len() > self.max_cluster_size {
                let ids: Vec<String> = community.into_iter().collect();
                let mut start = 0;
                while start < ids.len() {
                    let end = (start + self.max_cluster_size).min(ids.len());
                    let slice = &ids[start..end];
                    result.push(slice.iter().cloned().collect());
                    start = end;
                }
            } else {
                result.push(community);
            }
        }

        result
    }

    /// Fallback when a sophisticated graph library is not available.
    ///
    /// This is kept private and unused directly in `detect` because the Rust
    /// version already uses a simple connected\-components approach.
    pub fn fallback_detect(
        &self,
        nodes: &[MemoryNode],
        edges: &[MemoryEdge],
        memory_id: &str,
    ) -> Vec<MemoryCluster> {
        let node_ids: HashSet<String> = nodes.iter().map(|n| n.id.clone()).collect();
        let mut adj: HashMap<String, HashSet<String>> = HashMap::new();

        for edge in edges {
            if node_ids.contains(&edge.source_id) && node_ids.contains(&edge.target_id) {
                adj.entry(edge.source_id.clone())
                    .or_default()
                    .insert(edge.target_id.clone());
                adj.entry(edge.target_id.clone())
                    .or_default()
                    .insert(edge.source_id.clone());
            }
        }

        let mut visited: HashSet<String> = HashSet::new();
        let mut communities: Vec<HashSet<String>> = Vec::new();

        for node in nodes {
            if visited.contains(&node.id) {
                continue;
            }

            let mut component: HashSet<String> = HashSet::new();
            let mut queue: VecDeque<String> = VecDeque::new();
            queue.push_back(node.id.clone());

            while let Some(current) = queue.pop_front() {
                if !visited.insert(current.clone()) {
                    continue;
                }
                component.insert(current.clone());

                if let Some(neighbors) = adj.get(&current) {
                    for neighbor in neighbors {
                        if !visited.contains(neighbor) {
                            queue.push_back(neighbor.clone());
                        }
                    }
                }
            }

            if component.len() >= self.min_cluster_size {
                communities.push(component);
            }
        }

        let node_by_id: HashMap<String, &MemoryNode> =
            nodes.iter().map(|n| (n.id.clone(), n)).collect();

        let mut clusters = Vec::new();

        for (i, community) in communities.into_iter().enumerate() {
            let mut community_nodes: Vec<&MemoryNode> = Vec::new();
            for nid in &community {
                if let Some(node) = node_by_id.get(nid) {
                    community_nodes.push(*node);
                }
            }

            let mut community_edges: Vec<&MemoryEdge> = Vec::new();
            for edge in edges {
                if community.contains(&edge.source_id) && community.contains(&edge.target_id) {
                    community_edges.push(edge);
                }
            }

            let summary = if !community_nodes.is_empty() {
                let names: Vec<String> = community_nodes
                    .iter()
                    .take(5)
                    .map(|n| n.name.clone())
                    .collect();
                let list = names.join(", ");
                format!("Cluster of {} entities: {}", community_nodes.len(), list)
            } else {
                "Empty community".to_string()
            };

            let entities: Vec<String> = community_nodes.iter().map(|n| n.name.clone()).collect();
            let edges_ids: Vec<String> = community_edges.iter().map(|e| e.id.clone()).collect();

            let cluster = MemoryCluster::new(
                i as i32,
                summary,
                entities,
                edges_ids,
                MemoryImportance::MEDIUM,
                1.0,
                1.0,
                Some(memory_id.to_string()),
                None,
            );
            clusters.push(cluster);
        }

        clusters
    }

    /// Generate summary for a community.
    async fn generate_summary(&mut self, nodes: &[&MemoryNode], edges: &[&MemoryEdge]) -> String {
        if nodes.is_empty() {
            return "Empty community".to_string();
        }

        if self.llm_adapter.is_some() {
            return self.llm_generate_summary(nodes, edges).await;
        }

        let names: Vec<String> = nodes.iter().take(5).map(|n| n.name.clone()).collect();

        if nodes.len() > 5 {
            format!(
                "Community containing: {} and {} more",
                names.join(", "),
                nodes.len() - 5
            )
        } else {
            format!("Community containing: {}", names.join(", "))
        }
    }

    /// Use LLM to generate summary.
    async fn llm_generate_summary(
        &mut self,
        nodes: &[&MemoryNode],
        edges: &[&MemoryEdge],
    ) -> String {
        let mut entity_descriptions = Vec::new();
        for node in nodes.iter().take(10) {
            let desc = node.description.as_deref().unwrap_or("no description");
            let short_desc: String = desc.chars().take(100).collect();
            entity_descriptions.push(format!(
                "• {} ({}): {}",
                node.name, node.entity_type, short_desc
            ));
        }

        let mut relationships = Vec::new();
        for edge in edges.iter().take(15) {
            let source_node = nodes.iter().find(|n| n.id == edge.source_id);
            let target_node = nodes.iter().find(|n| n.id == edge.target_id);

            if let (Some(s), Some(t)) = (source_node, target_node) {
                relationships.push(format!(
                    "• {} → {} → {}",
                    s.name, edge.relation_type, t.name
                ));
            }
        }

        let entities_block = entity_descriptions.join("\n");
        let relationships_block = if relationships.is_empty() {
            "No relationships".to_string()
        } else {
            relationships.join("\n")
        };

        let prompt = format!(
            "Summarize this community of related entities:\n\nENTITIES:\n{}\n\nRELATIONSHIPS:\n{}\n\nWrite a 2-3 sentence summary describing what this community is about.",
            entities_block, relationships_block
        );

        if let Some(llm) = self.llm_adapter.as_mut() {
            match llm.complete(&prompt, 0.1, 4000).await {
                Ok(text) => text.trim().to_string(),
                Err(_) => {
                    let names: Vec<String> = nodes.iter().take(5).map(|n| n.name.clone()).collect();
                    format!("Community containing: {}", names.join(", "))
                }
            }
        } else {
            let names: Vec<String> = nodes.iter().take(5).map(|n| n.name.clone()).collect();
            format!("Community containing: {}", names.join(", "))
        }
    }

    /// Calculate internal connectivity.
    ///
    /// Coherence is defined as: `actual_edges / max_edges`
    /// where `max_edges = n * (n\-1) / 2`.
    fn calculate_coherence(
        &self,
        community: &HashSet<String>,
        adj: &HashMap<String, HashSet<String>>,
    ) -> f64 {
        let n = community.len();
        if n <= 1 {
            return 1.0;
        }

        let mut actual_edges = 0usize;
        for node in community {
            if let Some(neighbors) = adj.get(node) {
                for neighbor in neighbors {
                    if community.contains(neighbor) {
                        actual_edges += 1;
                    }
                }
            }
        }

        // Each undirected edge counted twice.
        actual_edges /= 2;

        let max_edges = (n * (n - 1)) as f64 / 2.0;
        if max_edges <= 0.0 {
            1.0
        } else {
            (actual_edges as f64 / max_edges).min(1.0)
        }
    }

    /// Calculate edge density.
    ///
    /// Approximates `networkx.density` on the induced subgraph.
    fn calculate_density(
        &self,
        community: &HashSet<String>,
        adj: &HashMap<String, HashSet<String>>,
    ) -> f64 {
        let n = community.len();
        if n <= 1 {
            return 1.0;
        }

        let mut actual_edges = 0usize;
        for node in community {
            if let Some(neighbors) = adj.get(node) {
                for neighbor in neighbors {
                    if community.contains(neighbor) {
                        actual_edges += 1;
                    }
                }
            }
        }

        actual_edges /= 2;
        let max_edges = (n * (n - 1)) as f64 / 2.0;
        if max_edges <= 0.0 {
            0.5
        } else {
            actual_edges as f64 / max_edges
        }
    }
}
