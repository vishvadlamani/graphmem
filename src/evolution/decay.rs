use crate::evolution::importance::ImportanceScorer;
use crate::types::edge::MemoryEdge;
use crate::types::enums::{EvolutionType, MemoryState};
use crate::types::events::EvolutionEvent;
use crate::types::memory::{Memory, MemoryImportance};
use crate::types::node::MemoryNode;
use chrono::Utc;
use serde_json::{Map, Value, json};

/// Handles memory decay \(forgetting\) over time.
///
/// Decay behavior:
/// - Critical memories never decay.
/// - Higher importance results in slower decay.
/// - Frequently accessed memories decay more slowly.
/// - Memories can be archived instead of deleted for potential later rehydration.
///
/// This type applies decay to both nodes and edges within a `Memory` structure,
/// computing decay strength based on age, importance, access patterns, and
/// edge attributes such as weight and confidence.
pub struct MemoryDecay {
    /// Base half-life in days used as a starting point for decay calculations.
    ///
    /// This is combined with importance and access-based modifiers to determine
    /// the *effective* half-life of individual memory nodes and edges.
    pub half_life_days: f64,

    /// Minimum importance level required to prevent a node from being archived
    /// or deleted due to decay.
    ///
    /// Nodes with importance greater than or equal to this value are kept even
    /// if their decay strength falls below the normal archive or delete
    /// thresholds.
    pub min_importance_to_keep: MemoryImportance,

    /// Strength threshold at which nodes are archived.
    ///
    /// When a node's computed strength falls at or below this value, and the
    /// node's importance is below `min_importance_to_keep`, the node's state
    /// is set to `MemoryState::ARCHIVED`.
    pub archive_threshold: f64,

    /// Strength threshold at which nodes and edges are deleted.
    ///
    /// When an element's strength falls at or below this value, and it is not
    /// otherwise protected by importance constraints, the element's state is
    /// set to `MemoryState::DELETED`.
    pub delete_threshold: f64,

    /// Scorer used to update node importance based on the current state of the
    /// memory graph.
    pub importance_scorer: ImportanceScorer,
}

impl Default for MemoryDecay {
    /// Creates a `MemoryDecay` with default decay configuration.
    ///
    /// * `half_life_days` is set to `30.0`.
    /// * `min_importance_to_keep` is set to `MemoryImportance::VERY_LOW`.
    /// * `archive_threshold` is set to `0.2`.
    /// * `delete_threshold` is set to `0.05`.
    /// * `importance_scorer` is created with its own default configuration.
    fn default() -> Self {
        Self {
            half_life_days: 30.0,
            min_importance_to_keep: MemoryImportance::VERY_LOW,
            archive_threshold: 0.2,
            delete_threshold: 0.05,
            importance_scorer: ImportanceScorer::default(),
        }
    }
}

impl MemoryDecay {
    /// Creates a new `MemoryDecay` with explicit configuration.
    ///
    /// * `half_life_days`: base time in days for memory strength to halve.
    /// * `min_importance_to_keep`: minimum importance level required to prevent decay actions.
    /// * `archive_threshold`: strength threshold at or below which nodes are archived.
    /// * `delete_threshold`: strength threshold at or below which nodes and edges are deleted.
    pub fn new(
        half_life_days: f64,
        min_importance_to_keep: MemoryImportance,
        archive_threshold: f64,
        delete_threshold: f64,
        importance_scorer: ImportanceScorer,
    ) -> Self {
        Self {
            half_life_days,
            min_importance_to_keep,
            archive_threshold,
            delete_threshold,
            importance_scorer,
        }
    }

    /// Applies decay to all nodes and edges in the given `Memory`.
    ///
    /// This performs the following steps:
    /// 1. Decays nodes based on age, importance, and access patterns.
    /// 2. Decays edges based on age, weight, and confidence.
    /// 3. Resolves conflicts between edges with the same source and relation,
    ///    demoting lower-priority edges.
    ///
    /// * `memory`: the mutable memory structure to decay.
    /// * `current_time`: the current timestamp used to compute age. If `None`,
    ///   the current UTC time is used.
    ///
    /// Returns a vector of `EvolutionEvent` describing all changes performed.
    pub fn apply_decay(
        &mut self,
        memory: &mut Memory,
        current_time: Option<chrono::DateTime<Utc>>,
    ) -> Vec<EvolutionEvent> {
        let current_time = current_time.unwrap_or_else(Utc::now);
        let mut events: Vec<EvolutionEvent> = Vec::new();

        // Decay nodes
        let node_events = self._decay_nodes(memory, current_time);
        events.extend(node_events);

        // Decay edges
        let edge_events = self._decay_edges(memory, current_time);
        events.extend(edge_events);

        // Priority-based conflict resolution
        let conflict_events = self._resolve_conflicts(memory);
        events.extend(conflict_events);

        events
    }

    /// Resolves conflicting relationships using priority.
    ///
    /// When there are multiple edges sharing the same `source_id` and
    /// `relation_type` but pointing to different `target_id` values, this
    /// method treats them as conflicting. For each such group, the highest
    /// priority edge is kept as is, while lower-priority edges are:
    ///
    /// * Given importance `MemoryImportance::EPHEMERAL`.
    /// * Moved to the `MemoryState::ARCHIVED` state.
    ///
    /// This method mutates the edges in `memory` and returns a vector of
    /// `EvolutionEvent` describing all conflict resolutions performed.
    fn _resolve_conflicts(&self, memory: &mut Memory) -> Vec<EvolutionEvent> {
        use std::collections::HashMap;

        let mut events: Vec<EvolutionEvent> = Vec::new();
        let mut edge_groups: HashMap<String, Vec<MemoryEdge>> = HashMap::new();

        for edge in memory.edges.values() {
            let key = format!("{}|{}", edge.source_id, edge.relation_type.to_lowercase());
            edge_groups.entry(key).or_default().push(edge.clone());
        }

        for (_key, edges) in edge_groups.into_iter() {
            if edges.len() <= 1 {
                continue;
            }

            let targets: std::collections::HashSet<_> =
                edges.iter().map(|e| e.target_id.clone()).collect();
            if targets.len() <= 1 {
                continue;
            }

            let mut sorted_edges = edges;
            sorted_edges.sort_by(|a, b| {
                let pa = a
                    .properties
                    .get("priority")
                    .and_then(|v| v.as_i64())
                    .unwrap_or(0);
                let pb = b
                    .properties
                    .get("priority")
                    .and_then(|v| v.as_i64())
                    .unwrap_or(0);
                pb.cmp(&pa)
            });

            let highest_priority = sorted_edges[0]
                .properties
                .get("priority")
                .and_then(|v| v.as_i64())
                .unwrap_or(0);

            for edge in sorted_edges.iter().skip(1) {
                let edge_priority = edge
                    .properties
                    .get("priority")
                    .and_then(|v| v.as_i64())
                    .unwrap_or(0);
                if edge_priority < highest_priority {
                    let old_importance = edge.importance;

                    if let Some(existing_edge) = memory.edges.get_mut(&edge.id) {
                        let mut updates = serde_json::Map::new();

                        // set importance to EPHEMERAL
                        updates.insert(
                            "importance".to_string(),
                            json!(MemoryImportance::EPHEMERAL.value()),
                        );

                        // set state to ARCHIVED
                        updates.insert("state".to_string(), json!("ARCHIVED"));

                        let evolved = existing_edge.evolve(updates);
                        *existing_edge = evolved;
                    }

                    let event = EvolutionEvent {
                        id: uuid::Uuid::new_v4().to_string(),
                        evolution_type: EvolutionType::DECAY,
                        memory_id: memory.id.clone(),
                        affected_nodes: Vec::new(),
                        affected_edges: vec![edge.id.clone()],
                        before_state: Some({
                            let mut m = Map::new();
                            m.insert(
                                "importance".to_string(),
                                Value::String(old_importance.to_string()),
                            );
                            m
                        }),
                        after_state: Some({
                            let mut m = Map::new();
                            m.insert(
                                "importance".to_string(),
                                Value::String("EPHEMERAL".to_string()),
                            );
                            m.insert("state".to_string(), Value::String("ARCHIVED".to_string()));
                            m
                        }),
                        reason: "Superseded by higher-priority fact".to_string(),
                        metadata: Map::new(), // or your existing metadata type
                        timestamp: Utc::now(),
                        success: true,
                    };
                    events.push(event);
                }
            }
        }

        events
    }

    /// Decays nodes based on age and importance.
    ///
    /// This method:
    /// * Skips nodes that are already archived or deleted.
    /// * Skips nodes with `MemoryImportance::CRITICAL`.
    /// * Computes decay strength based on age, importance, and access count.
    /// * Queues nodes for archiving or deletion based on strength thresholds.
    /// * Updates node importance via `importance_scorer` when the node remains active.
    ///
    /// It mutates the nodes stored in `memory` and returns a list of
    /// `EvolutionEvent` that describe archiving, deletion, and importance
    /// adjustments.
    fn _decay_nodes(
        &mut self,
        memory: &mut Memory,
        current_time: chrono::DateTime<Utc>,
    ) -> Vec<EvolutionEvent> {
        let mut events: Vec<EvolutionEvent> = Vec::new();
        let mut nodes_to_archive: Vec<String> = Vec::new();
        let mut nodes_to_delete: Vec<String> = Vec::new();

        let all_edges: Vec<MemoryEdge> = memory.edges.values().cloned().collect();
        let all_nodes: Vec<MemoryNode> = memory.nodes.values().cloned().collect();

        for (node_id, node) in memory.nodes.clone().into_iter() {
            if node.state == MemoryState::ARCHIVED || node.state == MemoryState::DELETED {
                continue;
            }

            if node.importance == MemoryImportance::CRITICAL {
                continue;
            }

            let strength = self.calculate_strength(&node, current_time);

            if strength <= self.delete_threshold {
                nodes_to_delete.push(node_id.clone());
            } else if strength <= self.archive_threshold {
                nodes_to_archive.push(node_id.clone());
            } else {
                let new_importance = self
                    .importance_scorer
                    .update_importance(&node, &all_edges, &all_nodes);

                if new_importance != node.importance {
                    if let Some(existing_node) = memory.nodes.get_mut(&node_id) {
                        let mut updates = Map::new();
                        updates.insert("importance".to_string(), json!(new_importance.value()));

                        let evolved = existing_node.evolve(updates);
                        *existing_node = evolved;
                    }
                }
            }
        }

        for node_id in nodes_to_archive.into_iter() {
            if let Some(node) = memory.nodes.get(&node_id) {
                if node.importance.value() >= self.min_importance_to_keep.value() {
                    continue;
                }
            }

            if let Some(node) = memory.nodes.get_mut(&node_id) {
                let before_state = node.to_dict();

                let mut updates = Map::new();
                updates.insert("state".to_string(), json!("ARCHIVED"));
                let evolved = node.evolve(updates);
                *node = evolved;

                let mut before_map = Map::new();
                if let Some(state_val) = before_state.get("state") {
                    before_map.insert("state".to_string(), state_val.clone());
                }

                let mut after_map = Map::new();
                after_map.insert("state".to_string(), json!("ARCHIVED"));

                let event = EvolutionEvent {
                    id: uuid::Uuid::new_v4().to_string(),
                    evolution_type: EvolutionType::DECAY,
                    memory_id: memory.id.clone(),
                    affected_nodes: vec![node_id.clone()],
                    affected_edges: Vec::new(),
                    before_state: Some(before_map),
                    after_state: Some(after_map),
                    reason: "Memory strength below archive threshold".to_string(),
                    metadata: Map::new(),
                    timestamp: Utc::now(),
                    success: true,
                };
                events.push(event);
            }
        }

        for node_id in nodes_to_delete.into_iter() {
            if let Some(node) = memory.nodes.get(&node_id) {
                if node.importance.value() >= self.min_importance_to_keep.value() {
                    continue;
                }
            }

            if let Some(node) = memory.nodes.get_mut(&node_id) {
                // capture full state before change
                let before_state = node.to_dict();

                // build updates map for evolve: set state to DELETED
                let mut updates = Map::new();
                updates.insert("state".to_string(), json!("DELETED"));

                // evolve node using the single-arg API
                let evolved = node.evolve(updates);
                *node = evolved;

                // build before/after maps for the event payload
                let mut before_map = Map::new();
                if let Some(state_val) = before_state.get("state") {
                    before_map.insert("state".to_string(), state_val.clone());
                }

                let mut after_map = Map::new();
                after_map.insert("state".to_string(), json!("DELETED"));

                let event = EvolutionEvent {
                    id: uuid::Uuid::new_v4().to_string(),
                    evolution_type: EvolutionType::PRUNING,
                    memory_id: memory.id.clone(),
                    affected_nodes: vec![node_id.clone()],
                    affected_edges: Vec::new(),
                    before_state: Some(before_map),
                    after_state: Some(after_map),
                    reason: "Memory strength below delete threshold".to_string(),
                    metadata: Map::new(),
                    timestamp: Utc::now(),
                    success: true,
                };
                events.push(event);
            }
        }

        events
    }

    /// Decays edges based on age and strength.
    ///
    /// This method:
    /// * Skips edges already archived or deleted.
    /// * Skips edges with `MemoryImportance::CRITICAL`.
    /// * Immediately deletes edges connected to deleted nodes.
    /// * Computes decay strength based on age, weight, and confidence.
    /// * Weakens edges whose strength is below `0.5` but above
    ///   `delete_threshold` by scaling their weight.
    /// * Deletes edges whose strength is at or below `delete_threshold`.
    ///
    /// It mutates edges within `memory` and returns a list of `EvolutionEvent`
    /// for weakening and deletion operations.
    fn _decay_edges(
        &self,
        memory: &mut Memory,
        current_time: chrono::DateTime<Utc>,
    ) -> Vec<EvolutionEvent> {
        let mut events: Vec<EvolutionEvent> = Vec::new();
        let mut edges_to_weaken: Vec<(String, f64)> = Vec::new();
        let mut edges_to_delete: Vec<String> = Vec::new();

        for (edge_id, edge) in memory.edges.clone().into_iter() {
            if edge.state == MemoryState::ARCHIVED || edge.state == MemoryState::DELETED {
                continue;
            }

            if edge.importance == MemoryImportance::CRITICAL {
                continue;
            }

            let source_deleted = memory
                .nodes
                .get(&edge.source_id)
                .map(|n| n.state == MemoryState::DELETED)
                .unwrap_or(false);

            let target_deleted = memory
                .nodes
                .get(&edge.target_id)
                .map(|n| n.state == MemoryState::DELETED)
                .unwrap_or(false);

            if source_deleted || target_deleted {
                edges_to_delete.push(edge_id.clone());
                continue;
            }

            let strength = self.calculate_edge_strength(&edge, current_time);

            if strength <= self.delete_threshold {
                edges_to_delete.push(edge_id.clone());
            } else if strength < 0.5 {
                edges_to_weaken.push((edge_id.clone(), strength));
            }
        }

        // weaken edges
        for (edge_id, new_strength) in edges_to_weaken.into_iter() {
            if let Some(edge) = memory.edges.get_mut(&edge_id) {
                let old_weight = edge.weight;
                let new_weight = old_weight * new_strength;

                // build updates map for evolve: set weight
                let mut updates = Map::new();
                updates.insert("weight".to_string(), json!(new_weight));

                let evolved = edge.evolve(updates);
                *edge = evolved;

                let mut before_map = Map::new();
                before_map.insert("weight".to_string(), json!(old_weight));

                let mut after_map = Map::new();
                after_map.insert("weight".to_string(), json!(new_weight));

                let event = EvolutionEvent {
                    id: uuid::Uuid::new_v4().to_string(),
                    evolution_type: EvolutionType::DECAY,
                    memory_id: memory.id.clone(),
                    affected_nodes: Vec::new(),
                    affected_edges: vec![edge_id.clone()],
                    before_state: Some(before_map),
                    after_state: Some(after_map),
                    reason: "Edge decay over time".to_string(),
                    metadata: Map::new(),
                    timestamp: Utc::now(),
                    success: true,
                };
                events.push(event);
            }
        }

        // delete edges
        for edge_id in edges_to_delete.into_iter() {
            if let Some(edge) = memory.edges.get_mut(&edge_id) {
                let before_state = edge.to_dict();

                let mut updates = Map::new();
                updates.insert("state".to_string(), json!("DELETED"));

                let evolved = edge.evolve(updates);
                *edge = evolved;

                let mut before_map = Map::new();
                if let Some(state_val) = before_state.get("state") {
                    before_map.insert("state".to_string(), state_val.clone());
                }

                let mut after_map = Map::new();
                after_map.insert("state".to_string(), json!("DELETED"));

                let event = EvolutionEvent {
                    id: uuid::Uuid::new_v4().to_string(),
                    evolution_type: EvolutionType::PRUNING,
                    memory_id: memory.id.clone(),
                    affected_nodes: Vec::new(),
                    affected_edges: vec![edge_id.clone()],
                    before_state: Some(before_map),
                    after_state: Some(after_map),
                    reason: "Edge strength below threshold or connected to deleted node"
                        .to_string(),
                    metadata: Map::new(),
                    timestamp: Utc::now(),
                    success: true,
                };
                events.push(event);
            }
        }

        events
    }

    /// Calculates the current strength of a memory node.
    ///
    /// Formula:
    ///
    /// * `strength = exp(-0.693 * age_days / effective_half_life)`
    ///
    /// where:
    ///
    /// * `age_days` is the number of days since the node was last accessed.
    /// * `effective_half_life = half_life_days * importance_factor * access_factor`
    /// * `importance_factor = 0.5 + (importance.value / 20.0)` in the range \[0.5, 1.0\].
    /// * `access_factor = min(1.0, 0.5 + log(1 + access_count) / 10.0)`.
    ///
    /// Returns a value in the range \[0.0, 1.0\] where `1.0` represents full
    /// strength and `0.0` represents fully decayed.
    pub fn calculate_strength(
        &self,
        node: &MemoryNode,
        current_time: chrono::DateTime<Utc>,
    ) -> f64 {
        let age = current_time - node.accessed_at;
        let age_days = age.num_seconds() as f64 / 86_400.0;

        let importance_factor = 0.5 + (node.importance.value() as f64 / 20.0);

        let access_factor = {
            let v = 0.5 + ((1.0 + node.access_count as f64).ln() / 10.0);
            v.min(1.0)
        };

        let effective_half_life = self.half_life_days * importance_factor * access_factor;

        let strength = (-0.693_f64 * age_days / effective_half_life).exp();
        strength
    }

    /// Calculates the current strength of an edge.
    ///
    /// Formula:
    ///
    /// * `strength = exp(-0.693 * age_days / max(1.0, effective_half_life))`
    ///
    /// where:
    ///
    /// * `age_days` is the number of days since the edge was last accessed.
    /// * `effective_half_life = half_life_days * weight_factor * confidence_factor`
    /// * `weight_factor = min(1.0, weight / 5.0)`.
    /// * `confidence_factor` is the edge's confidence value.
    ///
    /// Returns a value in the range \[0.0, 1.0\] where `1.0` represents full
    /// strength and `0.0` represents fully decayed.
    pub fn calculate_edge_strength(
        &self,
        edge: &MemoryEdge,
        current_time: chrono::DateTime<Utc>,
    ) -> f64 {
        let age = current_time - edge.accessed_at;
        let age_days = age.num_seconds() as f64 / 86_400.0;

        let weight_factor = (edge.weight / 5.0).min(1.0);
        let confidence_factor = edge.confidence;

        let effective_half_life = self.half_life_days * weight_factor * confidence_factor;

        let strength = (-0.693_f64 * age_days / effective_half_life.max(1.0)).exp();
        strength
    }
}
