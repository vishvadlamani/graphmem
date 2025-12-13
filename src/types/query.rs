// rust
// `graphmem_core/types/query.rs`

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use serde_json::{Map as JsonMap, Value as JsonValue};

use crate::types::cluster::MemoryCluster;
use crate::types::edge::MemoryEdge;
use crate::types::enums::MemoryImportance;
use crate::types::node::MemoryNode;

/// Query and Response types.
///
/// Contains `MemoryQuery` and `MemoryResponse`.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MemoryQuery {
    /// A query against the memory system.
    ///
    /// Supports various query modes and filtering options.
    pub query: String,
    pub memory_id: Option<String>,
    /// semantic, exact, graph_traversal
    pub mode: String,
    pub top_k: i32,
    pub min_similarity: f64,
    pub min_importance: MemoryImportance,
    pub include_clusters: bool,
    pub include_context: bool,
    pub filters: JsonMap<String, JsonValue>,
    pub metadata: JsonMap<String, JsonValue>,
}

impl Default for MemoryQuery {
    fn default() -> Self {
        Self {
            query: String::new(),
            memory_id: None,
            mode: "semantic".to_string(),
            top_k: 10,
            min_similarity: 0.5,
            min_importance: MemoryImportance::EPHEMERAL,
            include_clusters: true,
            include_context: true,
            filters: JsonMap::new(),
            metadata: JsonMap::new(),
        }
    }
}

impl MemoryQuery {
    /// Create a new query.
    ///
    /// Mirrors the dataclass behavior: only `query` is required,
    /// all other fields use their default values.
    pub fn new(query: String) -> Self {
        Self {
            query,
            ..Self::default()
        }
    }

    /// Convert to dictionary for storage/serialization.
    ///
    /// Keys and value shapes match the dataclass `to_dict`.
    pub fn to_dict(&self) -> JsonMap<String, JsonValue> {
        let mut map = JsonMap::new();

        map.insert("query".to_string(), JsonValue::String(self.query.clone()));
        match &self.memory_id {
            Some(id) => {
                map.insert("memory_id".to_string(), JsonValue::String(id.clone()));
            }
            None => {
                map.insert("memory_id".to_string(), JsonValue::Null);
            }
        }
        map.insert("mode".to_string(), JsonValue::String(self.mode.clone()));
        map.insert("top_k".to_string(), JsonValue::from(self.top_k));
        map.insert(
            "min_similarity".to_string(),
            JsonValue::from(self.min_similarity),
        );
        map.insert(
            "min_importance".to_string(),
            JsonValue::from(self.min_importance as i32),
        );
        map.insert(
            "include_clusters".to_string(),
            JsonValue::from(self.include_clusters),
        );
        map.insert(
            "include_context".to_string(),
            JsonValue::from(self.include_context),
        );
        map.insert(
            "filters".to_string(),
            JsonValue::Object(self.filters.clone()),
        );
        map.insert(
            "metadata".to_string(),
            JsonValue::Object(self.metadata.clone()),
        );

        map
    }
}

#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MemoryResponse {
    /// Response from a memory query.
    ///
    /// Contains retrieved context, confidence scores, and answer generation.
    pub query: String,
    pub answer: String,
    pub confidence: f64,
    pub nodes: Vec<MemoryNode>,
    pub edges: Vec<MemoryEdge>,
    pub clusters: Vec<MemoryCluster>,
    pub context: String,
    pub sources: Vec<String>,
    pub metadata: JsonMap<String, JsonValue>,
    pub latency_ms: f64,
    pub timestamp: DateTime<Utc>,
}

impl Default for MemoryResponse {
    fn default() -> Self {
        Self {
            query: String::new(),
            answer: String::new(),
            confidence: 0.0,
            nodes: Vec::new(),
            edges: Vec::new(),
            clusters: Vec::new(),
            context: String::new(),
            sources: Vec::new(),
            metadata: JsonMap::new(),
            latency_ms: 0.0,
            timestamp: Utc::now(),
        }
    }
}

impl MemoryResponse {
    /// True if there are any nodes, edges, or clusters.
    ///
    /// Mirrors the `has_results` property semantics.
    pub fn has_results(&self) -> bool {
        !self.nodes.is_empty() || !self.edges.is_empty() || !self.clusters.is_empty()
    }

    /// Convert to dictionary for storage/serialization.
    ///
    /// Keys and value shapes match the dataclass `to_dict`.
    pub fn to_dict(&self) -> JsonMap<String, JsonValue> {
        let mut map = JsonMap::new();

        map.insert("query".to_string(), JsonValue::String(self.query.clone()));
        map.insert("answer".to_string(), JsonValue::String(self.answer.clone()));
        map.insert("confidence".to_string(), JsonValue::from(self.confidence));

        // nodes: List\[MemoryNode\] -> List\[dict\]
        let nodes_val: Vec<JsonValue> = self
            .nodes
            .iter()
            .map(|n| JsonValue::Object(n.to_dict()))
            .collect();
        map.insert("nodes".to_string(), JsonValue::Array(nodes_val));

        // edges: List\[MemoryEdge\] -> List\[dict\]
        let edges_val: Vec<JsonValue> = self
            .edges
            .iter()
            .map(|e| JsonValue::Object(e.to_dict()))
            .collect();
        map.insert("edges".to_string(), JsonValue::Array(edges_val));

        // clusters: List\[MemoryCluster\] -> List\[dict\]
        let clusters_val: Vec<JsonValue> = self
            .clusters
            .iter()
            .map(|c| JsonValue::Object(c.to_dict()))
            .collect();
        map.insert("clusters".to_string(), JsonValue::Array(clusters_val));

        map.insert(
            "context".to_string(),
            JsonValue::String(self.context.clone()),
        );

        let sources_val: Vec<JsonValue> = self
            .sources
            .iter()
            .map(|s| JsonValue::String(s.clone()))
            .collect();
        map.insert("sources".to_string(), JsonValue::Array(sources_val));

        map.insert(
            "metadata".to_string(),
            JsonValue::Object(self.metadata.clone()),
        );
        map.insert("latency_ms".to_string(), JsonValue::from(self.latency_ms));
        map.insert(
            "timestamp".to_string(),
            JsonValue::String(self.timestamp.to_rfc3339()),
        );

        map
    }
}
