// rust
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use serde_json::{Map as JsonMap, Value as JsonValue};

use crate::types::enums::MemoryImportance;

/// MemoryCluster \- Community/cluster of related entities.
///
/// Represents a cluster of related entities and their connecting edges.
/// Used for community detection and higher\-level summaries of the graph.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MemoryCluster {
    /// Unique identifier of the cluster.
    pub id: i32,

    /// Human\-readable summary of this cluster.
    pub summary: String,

    /// Entity node IDs that belong to this cluster.
    pub entities: Vec<String>,

    /// Edge IDs that are internal to this cluster.
    pub edges: Vec<String>,

    /// Importance of this cluster for retrieval and evolution.
    pub importance: MemoryImportance,

    /// Coherence score indicating how semantically coherent the cluster is.
    pub coherence_score: f64,

    /// Density of connections inside the cluster.
    pub density: f64,

    /// Timestamp when the cluster was created.
    pub created_at: DateTime<Utc>,

    /// Timestamp when the cluster was last updated.
    pub updated_at: DateTime<Utc>,

    /// Identifier of the memory this cluster belongs to.
    pub memory_id: Option<String>,

    /// Arbitrary metadata associated with this cluster.
    pub metadata: JsonMap<String, JsonValue>,
}

impl MemoryCluster {
    /// Create a new cluster.
    ///
    /// Caller is responsible for providing the `id`.
    /// `created_at` and `updated_at` default to now if not provided by the caller.
    pub fn new(
        id: i32,
        summary: String,
        entities: Vec<String>,
        edges: Vec<String>,
        importance: MemoryImportance,
        coherence_score: f64,
        density: f64,
        memory_id: Option<String>,
        metadata: Option<JsonMap<String, JsonValue>>,
    ) -> Self {
        let now = Utc::now();
        MemoryCluster {
            id,
            summary,
            entities,
            edges,
            importance,
            coherence_score,
            density,
            created_at: now,
            updated_at: now,
            memory_id,
            metadata: metadata.unwrap_or_default(),
        }
    }

    pub fn init(
        id: i32,
        entities: Vec<String>,
        summary: String,
        metadata: Option<JsonMap<String, JsonValue>>,
    ) -> Self {
        MemoryCluster {
            id,
            summary,
            entities,
            edges: Vec::new(),
            importance: MemoryImportance::MEDIUM,
            coherence_score: 0.0,
            density: 0.0,
            created_at: Utc::now(),
            updated_at: Utc::now(),
            memory_id: None,
            metadata: metadata.unwrap_or_default(),
        }
    }

    /// Convert to dictionary for storage/serialization.
    pub fn to_dict(&self) -> JsonMap<String, JsonValue> {
        let mut map = JsonMap::new();

        map.insert("id".to_string(), JsonValue::Number(self.id.into()));
        map.insert(
            "summary".to_string(),
            JsonValue::String(self.summary.clone()),
        );
        map.insert(
            "entities".to_string(),
            JsonValue::Array(
                self.entities
                    .iter()
                    .cloned()
                    .map(JsonValue::String)
                    .collect(),
            ),
        );
        map.insert(
            "edges".to_string(),
            JsonValue::Array(self.edges.iter().cloned().map(JsonValue::String).collect()),
        );
        map.insert(
            "importance".to_string(),
            JsonValue::Number((self.importance as u8).into()),
        );
        map.insert(
            "coherence_score".to_string(),
            JsonValue::Number(
                serde_json::Number::from_f64(self.coherence_score)
                    .unwrap_or_else(|| serde_json::Number::from_f64(0.0).unwrap()),
            ),
        );
        map.insert(
            "density".to_string(),
            JsonValue::Number(
                serde_json::Number::from_f64(self.density)
                    .unwrap_or_else(|| serde_json::Number::from_f64(0.0).unwrap()),
            ),
        );
        map.insert(
            "created_at".to_string(),
            JsonValue::String(self.created_at.to_rfc3339()),
        );
        map.insert(
            "updated_at".to_string(),
            JsonValue::String(self.updated_at.to_rfc3339()),
        );
        map.insert(
            "memory_id".to_string(),
            match &self.memory_id {
                Some(s) => JsonValue::String(s.clone()),
                None => JsonValue::Null,
            },
        );
        map.insert(
            "metadata".to_string(),
            JsonValue::Object(self.metadata.clone()),
        );

        map
    }

    /// Create from dictionary.
    ///
    /// Expects the same keys as produced by `to_dict`.
    pub fn from_dict(data: JsonMap<String, JsonValue>) -> Self {
        fn get_i32(map: &JsonMap<String, JsonValue>, key: &str) -> Option<i32> {
            map.get(key).and_then(|v| v.as_i64()).map(|v| v as i32)
        }

        fn get_string(map: &JsonMap<String, JsonValue>, key: &str) -> Option<String> {
            map.get(key).and_then(|v| v.as_str().map(|s| s.to_string()))
        }

        fn get_f64(map: &JsonMap<String, JsonValue>, key: &str) -> Option<f64> {
            map.get(key).and_then(|v| v.as_f64())
        }

        fn get_timestamp(map: &JsonMap<String, JsonValue>, key: &str) -> Option<DateTime<Utc>> {
            map.get(key)
                .and_then(|v| v.as_str())
                .and_then(|s| DateTime::parse_from_rfc3339(s).ok())
                .map(|dt| dt.with_timezone(&Utc))
        }

        fn get_string_vec(map: &JsonMap<String, JsonValue>, key: &str) -> Vec<String> {
            match map.get(key) {
                Some(JsonValue::Array(arr)) => arr
                    .iter()
                    .filter_map(|v| v.as_str().map(|s| s.to_string()))
                    .collect(),
                _ => Vec::new(),
            }
        }

        let id = get_i32(&data, "id").unwrap_or(0);
        let summary = get_string(&data, "summary").unwrap_or_default();
        let entities = get_string_vec(&data, "entities");
        let edges = get_string_vec(&data, "edges");

        let importance_val = data.get("importance").and_then(|v| v.as_i64()).unwrap_or(5);
        let importance =
            MemoryImportance::try_from(importance_val as u8).unwrap_or(MemoryImportance::MEDIUM);

        let coherence_score = get_f64(&data, "coherence_score").unwrap_or(0.0);
        let density = get_f64(&data, "density").unwrap_or(0.0);

        let created_at = get_timestamp(&data, "created_at").unwrap_or_else(Utc::now);
        let updated_at = get_timestamp(&data, "updated_at").unwrap_or_else(Utc::now);

        let memory_id = get_string(&data, "memory_id");

        let metadata = match data.get("metadata") {
            Some(JsonValue::Object(o)) => o.clone(),
            _ => JsonMap::new(),
        };

        MemoryCluster {
            id,
            summary,
            entities,
            edges,
            importance,
            coherence_score,
            density,
            created_at,
            updated_at,
            memory_id,
            metadata,
        }
    }
}
