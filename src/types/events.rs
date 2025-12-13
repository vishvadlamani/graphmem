// rust
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use serde_json::{Map as JsonMap, Value as JsonValue};
use uuid::Uuid;

use crate::types::enums::EvolutionType;

/// A record of memory evolution (consolidation, decay, etc.).
///
/// Provides audit trail for memory changes.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct EvolutionEvent {
    /// Unique identifier of the event.
    pub id: String,
    /// Type of evolution that occurred.
    pub evolution_type: EvolutionType,
    /// Identifier of the memory instance this event belongs to.
    pub memory_id: String,
    /// Identifiers of nodes affected by this event.
    pub affected_nodes: Vec<String>,
    /// Identifiers of edges affected by this event.
    pub affected_edges: Vec<String>,
    /// Optional snapshot of state before the evolution.
    pub before_state: Option<JsonMap<String, JsonValue>>,
    /// Optional snapshot of state after the evolution.
    pub after_state: Option<JsonMap<String, JsonValue>>,
    /// Human\-readable explanation of why the evolution happened.
    pub reason: String,
    /// Arbitrary additional metadata.
    pub metadata: JsonMap<String, JsonValue>,
    /// Timestamp of when the event was created.
    pub timestamp: DateTime<Utc>,
    /// Whether the evolution operation completed successfully.
    pub success: bool,
}

impl Default for EvolutionEvent {
    /// Construct a default event with a generated id and current timestamp.
    fn default() -> Self {
        EvolutionEvent {
            id: Uuid::new_v4().to_string(),
            evolution_type: EvolutionType::CONSOLIDATION,
            memory_id: String::new(),
            affected_nodes: Vec::new(),
            affected_edges: Vec::new(),
            before_state: None,
            after_state: None,
            reason: String::new(),
            metadata: JsonMap::new(),
            timestamp: Utc::now(),
            success: true,
        }
    }
}

impl EvolutionEvent {
    /// Create a new event with explicit fields.
    pub fn new(
        id: String,
        evolution_type: EvolutionType,
        memory_id: String,
        affected_nodes: Vec<String>,
        affected_edges: Vec<String>,
        before_state: Option<JsonMap<String, JsonValue>>,
        after_state: Option<JsonMap<String, JsonValue>>,
        reason: String,
        metadata: JsonMap<String, JsonValue>,
        timestamp: DateTime<Utc>,
        success: bool,
    ) -> Self {
        EvolutionEvent {
            id,
            evolution_type,
            memory_id,
            affected_nodes,
            affected_edges,
            before_state,
            after_state,
            reason,
            metadata,
            timestamp,
            success,
        }
    }

    /// Create a decay event for a single node.
    pub fn decay(node_id: impl Into<String>, reason: Option<String>) -> Self {
        EvolutionEvent {
            id: Uuid::new_v4().to_string(),
            evolution_type: EvolutionType::DECAY,
            memory_id: String::new(),
            affected_nodes: vec![node_id.into()],
            affected_edges: Vec::new(),
            before_state: None,
            after_state: None,
            reason: reason.unwrap_or_else(|| "Memory decay".to_string()),
            metadata: JsonMap::new(),
            timestamp: Utc::now(),
            success: true,
        }
    }

    /// Create a pruning event for a single node.
    pub fn pruning(node_id: impl Into<String>, reason: Option<String>) -> Self {
        EvolutionEvent {
            id: Uuid::new_v4().to_string(),
            evolution_type: EvolutionType::PRUNING,
            memory_id: String::new(),
            affected_nodes: vec![node_id.into()],
            affected_edges: Vec::new(),
            before_state: None,
            after_state: None,
            reason: reason.unwrap_or_else(|| "Memory pruning".to_string()),
            metadata: JsonMap::new(),
            timestamp: Utc::now(),
            success: true,
        }
    }

    /// Create a consolidation event for a set of nodes merged into one.
    ///
    /// The `after_state` map contains a single key `merged_node`.
    pub fn consolidation(
        node_ids: Vec<String>,
        merged_id: impl Into<String>,
        reason: Option<String>,
    ) -> Self {
        let mut after_state = JsonMap::new();
        after_state.insert(
            "merged_node".to_string(),
            JsonValue::String(merged_id.into()),
        );

        EvolutionEvent {
            id: Uuid::new_v4().to_string(),
            evolution_type: EvolutionType::CONSOLIDATION,
            memory_id: String::new(),
            affected_nodes: node_ids,
            affected_edges: Vec::new(),
            before_state: None,
            after_state: Some(after_state),
            reason: reason.unwrap_or_else(|| "Entity consolidation".to_string()),
            metadata: JsonMap::new(),
            timestamp: Utc::now(),
            success: true,
        }
    }

    /// Convert this event into a JSON map representation.
    ///
    /// Keys match the public field names.
    pub fn to_map(&self) -> JsonMap<String, JsonValue> {
        let mut map = JsonMap::new();

        map.insert("id".to_string(), JsonValue::String(self.id.clone()));
        map.insert(
            "evolution_type".to_string(),
            JsonValue::String(format!("{:?}", self.evolution_type)),
        );
        map.insert(
            "memory_id".to_string(),
            JsonValue::String(self.memory_id.clone()),
        );
        map.insert(
            "affected_nodes".to_string(),
            JsonValue::Array(
                self.affected_nodes
                    .iter()
                    .cloned()
                    .map(JsonValue::String)
                    .collect(),
            ),
        );
        map.insert(
            "affected_edges".to_string(),
            JsonValue::Array(
                self.affected_edges
                    .iter()
                    .cloned()
                    .map(JsonValue::String)
                    .collect(),
            ),
        );
        map.insert(
            "before_state".to_string(),
            match &self.before_state {
                Some(s) => JsonValue::Object(s.clone()),
                None => JsonValue::Null,
            },
        );
        map.insert(
            "after_state".to_string(),
            match &self.after_state {
                Some(s) => JsonValue::Object(s.clone()),
                None => JsonValue::Null,
            },
        );
        map.insert("reason".to_string(), JsonValue::String(self.reason.clone()));
        map.insert(
            "metadata".to_string(),
            JsonValue::Object(self.metadata.clone()),
        );
        map.insert(
            "timestamp".to_string(),
            JsonValue::String(self.timestamp.to_rfc3339()),
        );
        map.insert("success".to_string(), JsonValue::Bool(self.success));

        map
    }
}
