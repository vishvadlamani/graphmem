use crate::types::enums::EvolutionType;
use crate::types::events::EvolutionEvent;
use crate::types::memory::{Memory, MemoryImportance, MemoryState};
use serde_json::{Map, Value, json};

/// Memory Rehydration - Archive restoration.
///
/// Restores archived memories when they become relevant again.
/// Similar to memory recall that brings back previously archived
/// or forgotten information into an active state.
///
/// This component performs pure state transitions on existing
/// memory structures. It does not handle any external side effects
/// such as storage or I/O.
pub struct MemoryRehydration {
    /// Factor used to boost the importance score when a node
    /// is restored from an archived state to an active state.
    ///
    /// The new importance score is computed as:
    /// `min(10.0, current_score * importance_boost)`.
    /// This allows the importance to increase while still
    /// being capped at a maximum value.
    pub importance_boost: f32,

    /// Minimum importance that a restored node must have
    /// after the restoration process completes.
    ///
    /// If the computed importance after applying the boost
    /// is lower than this value, the node's importance is
    /// set to this minimum threshold.
    pub min_importance_after_restore: MemoryImportance,
}

impl MemoryRehydration {
    /// Creates a new rehydration handler.
    ///
    /// # Parameters
    ///
    /// * `importance_boost` - Factor to boost importance on restore.
    ///   Defaults to `2.0`, meaning the importance is doubled,
    ///   capped at a maximum score of `10.0`.
    /// * `min_importance_after_restore` - Minimum importance after restoration.
    ///   Defaults to `MemoryImportance::LOW`. If the computed importance
    ///   is below this level, it is raised to this value.
    pub fn new(importance_boost: f32, min_importance_after_restore: MemoryImportance) -> Self {
        Self {
            importance_boost,
            min_importance_after_restore,
        }
    }

    /// Creates a new rehydration handler with default values.
    ///
    /// The following defaults are applied:
    /// * `importance_boost` is set to `2.0`
    /// * `min_importance_after_restore` is set to `MemoryImportance::LOW`
    pub fn default() -> Self {
        Self {
            importance_boost: 2.0,
            min_importance_after_restore: MemoryImportance::LOW,
        }
    }

    /// Restore a single archived node to active state.
    ///
    /// This function looks up a node by `node_id` in the provided `memory`.
    /// If the node exists and is currently in the `ARCHIVED` state, it is
    /// transitioned to the `ACTIVE` state. Its importance is boosted based
    /// on `importance_boost`, capped at a maximum score of `10.0`, and then
    /// clamped so it is not lower than `min_importance_after_restore`.
    ///
    /// The node's access metadata is also updated:
    /// * `accessed_at` is set to the current UTC time.
    /// * `access_count` is incremented by `1`.
    ///
    /// An `EvolutionEvent` is returned describing the state change.
    ///
    /// # Parameters
    ///
    /// * `node_id` - ID of the node to restore.
    /// * `memory` - Memory structure containing the node.
    /// * `reason` - Reason for restoration. Defaults to `Relevance detected`.
    ///
    /// # Returns
    ///
    /// * `Some(EvolutionEvent)` if restoration occurred.
    /// * `None` if the node does not exist or is not archived.
    pub fn rehydrate_node(
        &self,
        node_id: &str,
        memory: &mut Memory,
        reason: Option<&str>,
    ) -> Option<EvolutionEvent> {
        let reason = reason.unwrap_or("Relevance detected");

        if !memory.nodes.contains_key(node_id) {
            return None;
        }

        let node = match memory.nodes.get(node_id) {
            Some(n) => n.clone(),
            None => return None,
        };

        // Only restore archived nodes
        if node.state != MemoryState::ARCHIVED {
            return None;
        }

        // Calculate new importance
        let current_score = node.importance.value() as f32;
        let boosted = current_score * self.importance_boost;
        let new_score = boosted.min(10.0);
        let new_importance = MemoryImportance::from_score(new_score.into());

        // Ensure minimum importance
        let mut final_importance = new_importance;
        if final_importance.value() < self.min_importance_after_restore.value() {
            final_importance = self.min_importance_after_restore;
        }

        // Capture state before modification
        let before_state = node.to_dict();

        // Build change map for evolve
        let mut changes: Map<String, Value> = Map::new();
        changes.insert("state".to_string(), json!(MemoryState::ACTIVE));
        changes.insert("importance".to_string(), json!(final_importance));
        changes.insert("accessed_at".to_string(), json!(chrono::Utc::now()));
        changes.insert("access_count".to_string(), json!(node.access_count + 1));

        // Restore node
        let evolved = node.evolve(changes);
        memory.nodes.insert(node_id.to_string(), evolved);

        // Build before_state (only the fields we care about)
        let before_state_filtered: Map<String, Value> = {
            let mut map = Map::new();
            if let Some(state) = before_state.get("state") {
                map.insert("state".to_string(), state.clone());
            }
            if let Some(importance) = before_state.get("importance") {
                map.insert("importance".to_string(), importance.clone());
            }
            map
        };

        // Build after_state
        let mut after_state: Map<String, Value> = Map::new();
        after_state.insert("state".to_string(), json!(MemoryState::ACTIVE));
        // Replace `as_str` with whatever your API exposes (e.g. `to_string`, `label`, etc.).
        after_state.insert("importance".to_string(), json!(final_importance.value()));

        let metadata: Map<String, Value> = Map::new();

        Some(EvolutionEvent {
            id: uuid::Uuid::new_v4().to_string(),
            evolution_type: EvolutionType::REHYDRATION,
            memory_id: memory.id.clone(),
            affected_nodes: vec![node_id.to_string()],
            affected_edges: Vec::new(),
            before_state: Some(before_state_filtered),
            after_state: Some(after_state),
            reason: reason.to_string(),
            metadata,
            success: true,
            timestamp: chrono::Utc::now(),
        })
    }

    /// Restore archived nodes related to a given node.
    ///
    /// This function performs a breadth-first traversal over the memory graph,
    /// starting from the provided `node_id`. It explores up to `depth` hops
    /// away from the starting node by following edges in both directions.
    ///
    /// For each discovered neighbor node:
    /// * If it is in the `ARCHIVED` state, `rehydrate_node` is called.
    /// * Any resulting `EvolutionEvent` is collected.
    ///
    /// Only nodes that are connected by edges and are archived are considered
    /// for restoration.
    ///
    /// # Parameters
    ///
    /// * `node_id` - ID of the active node from which the search starts.
    /// * `memory` - Memory structure to search.
    /// * `depth` - How many hops to consider. Defaults to `1`.
    ///
    /// # Returns
    ///
    /// * A list of `EvolutionEvent` values describing all restorations that
    ///   occurred during the traversal.
    pub fn rehydrate_related(
        &self,
        node_id: &str,
        memory: &mut Memory,
        depth: Option<usize>,
    ) -> Vec<EvolutionEvent> {
        let depth = depth.unwrap_or(1);

        let mut events: Vec<EvolutionEvent> = Vec::new();
        let mut visited: std::collections::HashSet<String> = std::collections::HashSet::new();
        let mut frontier: std::collections::HashSet<String> = std::collections::HashSet::new();

        visited.insert(node_id.to_string());
        frontier.insert(node_id.to_string());

        for _ in 0..depth {
            let mut new_frontier: std::collections::HashSet<String> =
                std::collections::HashSet::new();

            let mut neighbor_ids: Vec<String> = Vec::new();

            for current_id in frontier.iter() {
                for edge in memory.edges.values() {
                    let neighbor_id = if edge.source_id == *current_id {
                        Some(edge.target_id.as_str())
                    } else if edge.target_id == *current_id {
                        Some(edge.source_id.as_str())
                    } else {
                        None
                    };

                    if let Some(neighbor) = neighbor_id {
                        if !visited.contains(neighbor) {
                            visited.insert(neighbor.to_string());
                            new_frontier.insert(neighbor.to_string());
                            neighbor_ids.push(neighbor.to_string());
                        }
                    }
                }
            }

            // 2\) Now we can mutably borrow `memory` to rehydrate neighbors
            for neighbor in neighbor_ids {
                if let Some(neighbor_node) = memory.nodes.get(&neighbor) {
                    if neighbor_node.state == MemoryState::ARCHIVED {
                        if let Some(event) = self.rehydrate_node(
                            &neighbor,
                            memory,
                            Some(&format!("Related to accessed node {}", node_id)),
                        ) {
                            events.push(event);
                        }
                    }
                }
            }

            frontier = new_frontier;
        }

        events
    }

    /// Restore archived nodes relevant to a query.
    ///
    /// This function implements a text-based relevance check to determine
    /// which archived nodes should be restored. It does not rely on any
    /// semantic embeddings, but instead uses direct string matching and
    /// word overlap.
    ///
    /// The matching rules are:
    /// * The node name is compared case-insensitively against the query.
    ///   If the name is contained in the query or the query is contained
    ///   in the name, it is considered a match.
    /// * All aliases of the node are checked; if any alias is found
    ///   in the query (case-insensitive), it is considered a match.
    /// * If there is still no match, the query and the node's name and
    ///   optional description are split into words (case-insensitive).
    ///   If at least two words overlap between query and node words,
    ///   it is considered a match.
    ///
    /// For each archived node that matches these criteria, the node is
    /// restored by calling `rehydrate_node`, and the resulting
    /// `EvolutionEvent` is collected.
    ///
    /// # Parameters
    ///
    /// * `query` - Query text to determine relevance.
    /// * `memory` - Memory structure to search.
    /// * `similarity_threshold` - Minimum similarity for restoration.
    ///   This parameter is present for interface completeness but is not
    ///   used in this text-only variant. Defaults to `0.7`.
    ///
    /// # Returns
    ///
    /// * A list of `EvolutionEvent` values for all nodes that were
    ///   restored because they matched the query.
    pub fn rehydrate_by_query(
        &self,
        query: &str,
        memory: &mut Memory,
        similarity_threshold: Option<f32>,
    ) -> Vec<EvolutionEvent> {
        let _similarity_threshold = similarity_threshold.unwrap_or(0.7);

        let mut events: Vec<EvolutionEvent> = Vec::new();
        let query_lower = query.to_lowercase();
        let query_words: std::collections::HashSet<String> = query_lower
            .split_whitespace()
            .map(|s| s.to_string())
            .collect();

        let node_ids: Vec<String> = memory.nodes.keys().cloned().collect();

        for node_id in node_ids {
            let node = match memory.nodes.get(&node_id) {
                Some(n) => n.clone(),
                None => continue,
            };

            if node.state != MemoryState::ARCHIVED {
                continue;
            }

            let mut matched = false;

            // Check name
            let name_lower = node.name.to_lowercase();
            if name_lower.contains(&query_lower) || query_lower.contains(&name_lower) {
                matched = true;
            }

            // Check aliases
            if !matched {
                for alias in &node.aliases {
                    let alias_lower = alias.to_lowercase();
                    if query_lower.contains(&alias_lower) {
                        matched = true;
                        break;
                    }
                }
            }

            // Check word overlap
            if !matched {
                let mut node_words: std::collections::HashSet<String> = name_lower
                    .split_whitespace()
                    .map(|s| s.to_string())
                    .collect();

                if let Some(description) = &node.description {
                    for w in description.to_lowercase().split_whitespace() {
                        node_words.insert(w.to_string());
                    }
                }

                let overlap = query_words.intersection(&node_words).count();

                if overlap >= 2 {
                    matched = true;
                }
            }

            if matched {
                if let Some(event) = self.rehydrate_node(
                    &node_id,
                    memory,
                    Some(&format!(
                        "Matches query: {}",
                        &query.chars().take(50).collect::<String>()
                    )),
                ) {
                    events.push(event);
                }
            }
        }

        events
    }
}
