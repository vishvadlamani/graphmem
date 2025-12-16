use crate::adapters::embeddings::EmbeddingAdapter;
use crate::types::edge::MemoryEdge;
use crate::types::enums::EvolutionType;
use crate::types::events::EvolutionEvent;
use crate::types::memory::{Memory, MemoryImportance};
use crate::types::node::MemoryNode;
use chrono::Utc;
use regex::Regex;
use std::collections::{HashMap, HashSet};
use std::f32;

/// Memory Consolidation - Entity merging algorithms.
///
/// Merges related memories to create stronger, more coherent knowledge.
/// Like human memory consolidation during sleep.
///
/// This contains the PURE LOGIC parts that don't require LLM.
/// LLM-based consolidation (for smart matching) requires an adapter.
///
pub struct MemoryConsolidation {
    /// Optional embedding provider for semantic matching
    pub embedding_adapter: Option<Box<dyn EmbeddingAdapter + Send + Sync>>,
    /// Threshold for considering entities similar
    pub similarity_threshold: f32,
    /// Minimum occurrences before merging
    pub min_occurrences_to_merge: i32,
    /// Whether to create synthesized memories
    pub synthesis_enabled: bool,
}

impl MemoryConsolidation {
    /// Initialize consolidation handler.
    ///
    /// Args:
    ///     embedding_adapter: Optional embedding provider for semantic matching
    ///     similarity_threshold: Threshold for considering entities similar
    ///     min_occurrences_to_merge: Minimum occurrences before merging
    ///     synthesis_enabled: Whether to create synthesized memories
    pub fn new(
        embedding_adapter: Option<Box<dyn EmbeddingAdapter + Send + Sync>>,
        similarity_threshold: f32,
        min_occurrences_to_merge: i32,
        synthesis_enabled: bool,
    ) -> Self {
        Self {
            embedding_adapter,
            similarity_threshold,
            min_occurrences_to_merge,
            synthesis_enabled,
        }
    }

    /// Convenience constructor with Python-default values:
    /// * `embedding_adapter` = None
    /// * `similarity_threshold` = 0.85
    /// * `min_occurrences_to_merge` = 2
    /// * `synthesis_enabled` = true
    pub fn default_py() -> Self {
        Self {
            embedding_adapter: None,
            similarity_threshold: 0.85,
            min_occurrences_to_merge: 2,
            synthesis_enabled: true,
        }
    }

    /// Consolidate memories.
    ///
    /// Args:
    ///     memory: Memory to consolidate
    ///
    /// Returns:
    ///     List of evolution events
    pub fn consolidate(&self, memory: &mut Memory) -> Vec<EvolutionEvent> {
        let mut events: Vec<EvolutionEvent> = Vec::new();

        // 1. Find and merge similar entities
        let merge_events = self.consolidate_entities(memory);
        events.extend(merge_events);

        // 2. Strengthen frequently co-occurring edges
        let reinforce_events = self.reinforce_edges(memory);
        events.extend(reinforce_events);

        // 3. Synthesize new knowledge (optional)
        if self.synthesis_enabled {
            let synthesis_events = self.synthesize_knowledge(memory);
            events.extend(synthesis_events);
        }

        events
    }

    /// Find and merge similar entities using pure algorithms.
    fn consolidate_entities(&self, memory: &mut Memory) -> Vec<EvolutionEvent> {
        let mut events: Vec<EvolutionEvent> = Vec::new();

        let nodes_vec: Vec<MemoryNode> = memory.nodes.values().cloned().collect();
        if nodes_vec.len() < 2 {
            return events;
        }

        // Group nodes by entity type for efficiency
        let mut type_groups: HashMap<String, Vec<MemoryNode>> = HashMap::new();
        for node in nodes_vec {
            let key = node.entity_type.to_lowercase();
            type_groups.entry(key).or_default().push(node);
        }

        // Find merge candidates within each type
        let mut all_merge_groups: Vec<HashSet<String>> = Vec::new();

        for (_entity_type, type_nodes) in type_groups.into_iter() {
            if type_nodes.len() < 2 {
                continue;
            }

            // Use embedding-based or rule-based matching
            let merge_groups = self.find_duplicates(&type_nodes);
            all_merge_groups.extend(merge_groups);
        }

        // Perform merges
        let mut processed_nodes: HashSet<String> = HashSet::new();

        for group in all_merge_groups {
            if group.len() < 2 {
                continue;
            }

            // Skip if any node already processed
            if group.iter().any(|nid| processed_nodes.contains(nid)) {
                continue;
            }

            let mut group_nodes: Vec<MemoryNode> = Vec::new();
            for nid in group.iter() {
                if let Some(n) = memory.nodes.get(nid) {
                    group_nodes.push(n.clone());
                }
            }
            if group_nodes.len() < 2 {
                continue;
            }

            let (merged_node, affected_edges) = self.merge_nodes(&group_nodes, memory);
            processed_nodes.extend(group.iter().cloned());

            // Record event
            let affected_nodes: Vec<String> = group.iter().cloned().collect();

            let before_state_val = serde_json::json!({
                "node_count": affected_nodes.len(),
            });

            let after_state_val = serde_json::json!({
                "merged_node": merged_node.id,
            });

            let before_state = before_state_val.as_object().cloned().unwrap_or_default();

            let after_state = after_state_val.as_object().cloned().unwrap_or_default();

            let reason = format!(
                "Merged {} similar entities into '{}'",
                affected_nodes.len(),
                merged_node.name
            );

            events.push(EvolutionEvent {
                evolution_type: EvolutionType::CONSOLIDATION,
                memory_id: memory.id.clone(),
                affected_nodes,
                affected_edges,
                before_state: Some(before_state),
                after_state: Some(after_state),
                reason,
                // fill required fields like `id`, `metadata`, `timestamp`, etc.
                ..Default::default()
            });
        }

        events
    }

    /// Find duplicate entities using rule-based matching.
    fn find_duplicates(&self, nodes: &[MemoryNode]) -> Vec<HashSet<String>> {
        let mut merge_groups: Vec<HashSet<String>> = Vec::new();
        let mut processed: HashSet<String> = HashSet::new();

        // Get embeddings if adapter available
        let mut embeddings_map: HashMap<String, Vec<f32>> = HashMap::new();
        if let Some(adapter) = &self.embedding_adapter {
            for node in nodes {
                let text = node
                    .description
                    .as_ref()
                    .cloned()
                    .unwrap_or_else(|| node.name.clone());
                if let Some(emb) = adapter.embed_text(&text) {
                    if !emb.is_empty() {
                        embeddings_map.insert(node.id.clone(), emb);
                    }
                }
            }
        }

        // Find similar pairs
        for (i, node_a) in nodes.iter().enumerate() {
            if processed.contains(&node_a.id) {
                continue;
            }

            let mut similar_group: HashSet<String> = HashSet::new();
            similar_group.insert(node_a.id.clone());

            for node_b in nodes.iter().skip(i + 1) {
                if processed.contains(&node_b.id) {
                    continue;
                }

                if self.are_similar(node_a, node_b, &embeddings_map) {
                    similar_group.insert(node_b.id.clone());
                }
            }

            if similar_group.len() >= 2 {
                merge_groups.push(similar_group.clone());
                processed.extend(similar_group.into_iter());
            }
        }

        merge_groups
    }

    /// Check if two entities are similar enough to merge.
    ///
    /// Pure logic - no LLM calls.
    ///
    /// Checks:
    /// 1. Exact name match
    /// 2. Alias overlap
    /// 3. Name containment
    /// 4. Token overlap
    /// 5. Embedding similarity
    pub fn are_similar(
        &self,
        node_a: &MemoryNode,
        node_b: &MemoryNode,
        embeddings_map: &HashMap<String, Vec<f32>>,
    ) -> bool {
        let name_a = node_a
            .canonical_name
            .as_ref()
            .cloned()
            .unwrap_or_else(|| node_a.name.clone());
        let name_b = node_b
            .canonical_name
            .as_ref()
            .cloned()
            .unwrap_or_else(|| node_b.name.clone());

        let name_a_l = name_a.to_lowercase().trim().to_string();
        let name_b_l = name_b.to_lowercase().trim().to_string();

        // 1. Exact name match (case-insensitive)
        if name_a_l == name_b_l {
            return true;
        }

        // 2. Alias overlap
        let aliases_a: HashSet<String> = node_a.aliases.iter().cloned().collect();
        let aliases_b: HashSet<String> = node_b.aliases.iter().cloned().collect();

        if !aliases_a.is_empty() && !aliases_b.is_empty() {
            let inter: HashSet<_> = aliases_a.intersection(&aliases_b).collect();
            if !inter.is_empty() {
                return true;
            }
        }

        // Check lowercase alias overlap
        let aliases_a_lower: HashSet<String> = node_a
            .aliases
            .iter()
            .map(|a| a.to_lowercase().trim().to_string())
            .collect();
        let aliases_b_lower: HashSet<String> = node_b
            .aliases
            .iter()
            .map(|b| b.to_lowercase().trim().to_string())
            .collect();

        let inter_l: HashSet<_> = aliases_a_lower.intersection(&aliases_b_lower).collect();
        if !inter_l.is_empty() {
            return true;
        }

        // 3. Name in aliases
        if aliases_b_lower.contains(&name_a_l) {
            return true;
        }
        if aliases_a_lower.contains(&name_b_l) {
            return true;
        }

        // 4. Name containment
        let name_a_lower = name_a.to_lowercase();
        let name_b_lower = name_b.to_lowercase();
        if name_a_lower.contains(&name_b_lower) || name_b_lower.contains(&name_a_lower) {
            return true;
        }

        // 5. Token overlap
        let re = Regex::new(r"\b[a-z]{2,}\b").unwrap();
        let mut tokens_a: HashSet<String> = re
            .find_iter(&name_a_lower)
            .map(|m| m.as_str().to_string())
            .collect();
        let mut tokens_b: HashSet<String> = re
            .find_iter(&name_b_lower)
            .map(|m| m.as_str().to_string())
            .collect();

        let stopwords: HashSet<&str> = [
            "the",
            "dr",
            "mr",
            "ms",
            "mrs",
            "prof",
            "professor",
            "inc",
            "corp",
            "llc",
        ]
        .iter()
        .cloned()
        .collect();

        tokens_a.retain(|t| !stopwords.contains(t.as_str()));
        tokens_b.retain(|t| !stopwords.contains(t.as_str()));

        if !tokens_a.is_empty() && !tokens_b.is_empty() {
            let overlap: usize = tokens_a.intersection(&tokens_b).count();
            let min_tokens = std::cmp::min(tokens_a.len(), tokens_b.len());
            if min_tokens > 0 && (overlap as f32) / (min_tokens as f32) >= 0.5 {
                // Token overlap - check embedding to confirm
                let emb_a = embeddings_map.get(&node_a.id);
                let emb_b = embeddings_map.get(&node_b.id);
                if let (Some(ea), Some(eb)) = (emb_a, emb_b) {
                    let sim = self.cosine_similarity(ea, eb);
                    if sim >= 0.60 {
                        return true;
                    }
                }
            }
        }

        // 6. Embedding similarity (if available)
        let emb_a = embeddings_map.get(&node_a.id);
        let emb_b = embeddings_map.get(&node_b.id);

        if let (Some(ea), Some(eb)) = (emb_a, emb_b) {
            let similarity = self.cosine_similarity(ea, eb);
            if similarity >= self.similarity_threshold {
                return true;
            }
        }

        false
    }

    /// Calculate cosine similarity between two vectors.
    fn cosine_similarity(&self, a: &Vec<f32>, b: &Vec<f32>) -> f32 {
        let mut dot: f32 = 0.0;
        let mut norm_a: f32 = 0.0;
        let mut norm_b: f32 = 0.0;

        let len = std::cmp::min(a.len(), b.len());
        for i in 0..len {
            dot += a[i] * b[i];
            norm_a += a[i] * a[i];
            norm_b += b[i] * b[i];
        }

        if norm_a == 0.0 || norm_b == 0.0 {
            return 0.0;
        }

        dot / (norm_a.sqrt() * norm_b.sqrt())
    }

    /// Merge multiple nodes into one.
    fn merge_nodes(&self, nodes: &[MemoryNode], memory: &mut Memory) -> (MemoryNode, Vec<String>) {
        // Choose the best name (longest/most complete)
        let mut best_node = nodes[0].clone();
        for n in nodes.iter() {
            let key_best = (best_node.name.len(), best_node.access_count);
            let key_n = (n.name.len(), n.access_count);
            if key_n > key_best {
                best_node = n.clone();
            }
        }

        // Collect all aliases
        let mut all_aliases: HashSet<String> = HashSet::new();
        let mut all_descriptions: HashSet<String> = HashSet::new();
        let mut total_access: i64 = 0;
        let mut highest_importance = MemoryImportance::EPHEMERAL;

        for node in nodes {
            for a in node.aliases.iter() {
                all_aliases.insert(a.clone());
            }
            all_aliases.insert(node.name.clone());
            if let Some(desc) = &node.description {
                all_descriptions.insert(desc.clone());
            }
            total_access += node.access_count;
            if node.importance.value() > highest_importance.value() {
                highest_importance = node.importance.clone();
            }
        }

        // Create merged node
        let merged_from: Vec<String> = nodes.iter().map(|n| n.id.clone()).collect();

        let mut properties = best_node.properties.clone();
        properties.insert(
            "merged_from".to_string(),
            serde_json::json!(merged_from.clone()),
        );
        properties.insert(
            "merge_count".to_string(),
            serde_json::json!(nodes.len() as i64),
        );

        let description = self
            .best_description(&all_descriptions)
            .or(best_node.description.clone());

        let merged = MemoryNode {
            id: best_node.id.clone(),
            name: best_node.name.clone(),
            entity_type: best_node.entity_type.clone(),
            description,
            canonical_name: best_node
                .canonical_name
                .clone()
                .or_else(|| Some(best_node.name.clone())),
            aliases: all_aliases.into_iter().collect(),
            embedding: best_node.embedding.clone(),
            properties,
            importance: highest_importance,
            access_count: total_access,
            user_id: best_node.user_id.clone(),
            memory_id: Some(memory.id.clone()),
            // new fields: copy from best_node or set defaults
            state: best_node.state.clone(),
            created_at: best_node.created_at,
            updated_at: best_node.updated_at,
            accessed_at: best_node.accessed_at,
        };

        // Update edges to point to merged node
        let mut affected_edges: Vec<String> = Vec::new();
        let merged_id = merged.id.clone();

        let node_ids_to_merge: HashSet<String> = nodes
            .iter()
            .map(|n| n.id.clone())
            .filter(|id| id.as_str() != merged_id)
            .collect();

        let mut new_edges: HashMap<String, MemoryEdge> = HashMap::new();

        for (edge_id, edge) in memory.edges.iter() {
            let mut updated = false;
            let mut new_source = edge.source_id.clone();
            let mut new_target = edge.target_id.clone();

            if node_ids_to_merge.contains(&edge.source_id) {
                new_source = merged_id.clone();
                updated = true;
            }
            if node_ids_to_merge.contains(&edge.target_id) {
                new_target = merged_id.clone();
                updated = true;
            }

            if updated {
                let mut evolved = edge.clone();
                evolved.source_id = new_source;
                evolved.target_id = new_target;
                affected_edges.push(edge_id.clone());
                new_edges.insert(edge_id.clone(), evolved);
            }
        }

        // Apply updated edges and remove old nodes
        for (edge_id, evolved) in new_edges.into_iter() {
            memory.edges.insert(edge_id, evolved);
        }

        for node in nodes {
            if node.id == merged_id {
                continue;
            }
            memory.nodes.remove(&node.id);
        }

        // Add/update merged node
        memory.nodes.insert(merged.id.clone(), merged.clone());

        (merged, affected_edges)
    }

    /// Strengthen edges that appear multiple times.
    fn reinforce_edges(&self, memory: &mut Memory) -> Vec<EvolutionEvent> {
        let mut events: Vec<EvolutionEvent> = Vec::new();

        // Group edges by (source, target, relation)
        let mut edge_groups: HashMap<(String, String, String), Vec<MemoryEdge>> = HashMap::new();

        for edge in memory.edges.values() {
            let key = (
                edge.source_id.clone(),
                edge.target_id.clone(),
                edge.relation_type.clone(),
            );
            edge_groups.entry(key).or_default().push(edge.clone());
        }

        // Merge duplicate edges
        for (_key, edges) in edge_groups.into_iter() {
            if edges.len() < 2 {
                continue;
            }

            // Keep strongest edge, reinforce it
            let mut strongest = edges[0].clone();
            for e in edges.iter() {
                let key_s = (strongest.weight, strongest.confidence);
                let key_e = (e.weight, e.confidence);
                if key_e > key_s {
                    strongest = e.clone();
                }
            }

            // Combine weights and confidence
            let total_weight: f64 = edges.iter().map(|e| e.weight).sum();
            let avg_confidence: f64 =
                edges.iter().map(|e| e.confidence).sum::<f64>() / (edges.len() as f64);

            let mut reinforced = strongest.clone();
            reinforced.weight = f64::min(10.0, total_weight);
            reinforced.confidence = f64::min(1.0, avg_confidence * 1.1);

            // Remove duplicates, keep reinforced
            let reinforced_id = reinforced.id.clone();
            for e in edges.iter() {
                if e.id != reinforced_id {
                    memory.edges.remove(&e.id);
                }
            }

            memory
                .edges
                .insert(reinforced_id.clone(), reinforced.clone());

            let before_state_val = serde_json::json!({
                "edge_count": edges.len(),
            });
            let after_state_val = serde_json::json!({
                "weight": reinforced.weight,
                "confidence": reinforced.confidence,
            });
            let before_state = before_state_val.as_object().cloned().unwrap_or_default();
            let after_state = after_state_val.as_object().cloned().unwrap_or_default();

            events.push(EvolutionEvent {
                evolution_type: EvolutionType::REINFORCEMENT,
                memory_id: memory.id.clone(),
                affected_nodes: Vec::new(),
                affected_edges: vec![reinforced_id],
                before_state: Some(before_state),
                after_state: Some(after_state),
                reason: format!("Reinforced edge from {} occurrences", edges.len()),
                ..Default::default()
            });
        }

        events
    }

    /// Create new knowledge by inferring from patterns.
    fn synthesize_knowledge(&self, memory: &mut Memory) -> Vec<EvolutionEvent> {
        let mut events: Vec<EvolutionEvent> = Vec::new();

        // Look for transitive relationships (A->B, B->C implies A->C)

        // Build adjacency
        let mut outgoing: HashMap<String, Vec<MemoryEdge>> = HashMap::new();
        for edge in memory.edges.values() {
            outgoing
                .entry(edge.source_id.clone())
                .or_default()
                .push(edge.clone());
        }

        let mut new_edges: Vec<MemoryEdge> = Vec::new();
        let mut existing_pairs: HashSet<(String, String)> = memory
            .edges
            .values()
            .map(|e| (e.source_id.clone(), e.target_id.clone()))
            .collect();

        let node_ids: Vec<String> = memory.nodes.keys().cloned().collect();

        for node_a_id in node_ids {
            let edges_a = outgoing.get(&node_a_id).cloned().unwrap_or_default();

            for edge_ab in edges_a.iter() {
                let node_b_id = edge_ab.target_id.clone();
                let edges_b = outgoing.get(&node_b_id).cloned().unwrap_or_default();

                for edge_bc in edges_b.iter() {
                    let node_c_id = edge_bc.target_id.clone();

                    // Skip if A == C
                    if node_a_id == node_c_id {
                        continue;
                    }

                    // Skip if A->C already exists
                    if existing_pairs.contains(&(node_a_id.clone(), node_c_id.clone())) {
                        continue;
                    }

                    // Only infer if both edges are strong
                    if edge_ab.confidence < 0.7 || edge_bc.confidence < 0.7 {
                        continue;
                    }

                    // Create inferred edge
                    let weight = f64::min(edge_ab.weight, edge_bc.weight) * 0.5;
                    let confidence = edge_ab.confidence * edge_bc.confidence * 0.8;

                    let mut properties = serde_json::Map::new();
                    properties.insert("inferred".to_string(), serde_json::json!(true));
                    properties.insert("via_node".to_string(), serde_json::json!(node_b_id.clone()));
                    properties.insert(
                        "source_edges".to_string(),
                        serde_json::json!([edge_ab.id.clone(), edge_bc.id.clone()]),
                    );

                    // inside synthesize_knowledge, where is the inferred edge
                    let new_edge = MemoryEdge::new(
                        "".to_string(),                    // let `new` generate a deterministic id
                        node_a_id.clone(),                 // source_id
                        node_c_id.clone(),                 // target_id
                        "inferred_connection".to_string(), // relation_type
                        Some(properties),                  // properties
                        Some(format!(
                            "Inferred from {} and {}",
                            edge_ab.relation_type, edge_bc.relation_type
                        )), // description
                        Some(weight),                      // weight
                        Some(confidence),                  // confidence
                        None,                              // importance (defaults to MEDIUM)
                        None,                              // state (defaults to ACTIVE)
                        None,                              // created_at (defaults to now)
                        None,                              // updated_at (defaults to now)
                        None,                              // accessed_at (defaults to now)
                        None,                              // access_count (defaults to 0)
                        Some(memory.id.clone()),           // memory_id
                        None,                              // valid_from
                        None,                              // valid_until
                    );

                    new_edges.push(new_edge);
                    existing_pairs.insert((node_a_id.clone(), node_c_id));
                }
            }
        }

        // Add synthesized edges (limit to prevent explosion)
        for edge in new_edges.into_iter().take(10) {
            let added_edge = edge.clone();
            memory.add_edge(edge);

            let after_state_val = serde_json::json!({
                "edge_id": added_edge.id,
                "relation": added_edge.relation_type,
            });

            let after_state = after_state_val.as_object().cloned().unwrap_or_default();

            events.push(EvolutionEvent {
                id: "".to_string(),
                evolution_type: EvolutionType::SYNTHESIS,
                memory_id: memory.id.clone(),
                affected_nodes: Vec::new(),
                affected_edges: vec![added_edge.id.clone()],
                before_state: None,
                after_state: Some(after_state),
                reason: "Synthesized transitive relationship".to_string(),
                metadata: Default::default(),
                timestamp: Utc::now(),
                success: false,
            });
        }
        events
    }

    /// Choose the best description from a set.
    fn best_description(&self, descriptions: &HashSet<String>) -> Option<String> {
        if descriptions.is_empty() {
            return None;
        }
        let mut best: Option<String> = None;
        for d in descriptions.iter() {
            match &best {
                None => best = Some(d.clone()),
                Some(cur) => {
                    if d.len() > cur.len() {
                        best = Some(d.clone());
                    }
                }
            }
        }
        best
    }
}
