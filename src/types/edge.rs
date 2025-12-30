//! MemoryEdge \- Relationship edge in the knowledge graph.
//!
//! An edge in the memory graph representing a relationship.
//!
//! Edges connect nodes and carry relationship semantics.
//! Includes temporal validity intervals \[valid_from, valid_until\] for
//! tracking when relationships are valid (e.g., CEO tenure periods).

use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use serde_json::{Map as JsonMap, Value as JsonValue};
use sha2::{Digest, Sha256};

use crate::types::enums::{MemoryImportance, MemoryState};

/// An edge in the memory graph representing a relationship.
///
/// Edges connect nodes and carry relationship semantics.
/// Includes temporal validity intervals \[valid_from, valid_until\] for
/// tracking when relationships are valid (e.g., CEO tenure periods).
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MemoryEdge {
    /// Unique identifier of the edge.
    ///
    /// When empty during construction, it is initialized from a deterministic
    /// hash of `source_id`, `relation_type`, and `target_id`.
    pub id: String,

    /// Identifier of the source node.
    pub source_id: String,

    /// Identifier of the target node.
    pub target_id: String,

    /// Relationship type (e.g., `"friend_of"`, `"works_at"`).
    pub relation_type: String,

    /// Arbitrary key/value properties.
    pub properties: JsonMap<String, JsonValue>,

    /// Optional human\-readable description.
    pub description: Option<String>,

    /// Strength of the relationship.
    pub weight: f64,

    /// Confidence in the relationship (0\-1).
    pub confidence: f64,

    /// Importance level used for prioritization and decay.
    pub importance: MemoryImportance,

    /// Lifecycle state of the edge.
    pub state: MemoryState,

    /// Timestamp when the edge was created.
    pub created_at: DateTime<Utc>,

    /// Timestamp of the last update.
    pub updated_at: DateTime<Utc>,

    /// Timestamp of the last access.
    pub accessed_at: DateTime<Utc>,

    /// Number of times this edge has been accessed.
    pub access_count: i64,

    /// Identifier of the memory this edge belongs to.
    pub memory_id: Option<String>,

    /// Start of validity (None \= since creation).
    ///
    /// Used for tracking when facts are valid
    /// (e.g., `"X was CEO from 2018 to 2023"`).
    pub valid_from: Option<DateTime<Utc>>,

    /// End of validity (None \= still valid).
    pub valid_until: Option<DateTime<Utc>>,
}

impl Default for MemoryEdge {
    fn default() -> Self {
        let now: DateTime<Utc> = Utc::now();

        MemoryEdge {
            id: String::new(),
            source_id: String::new(),
            target_id: String::new(),
            relation_type: String::new(),
            properties: JsonMap::<String, JsonValue>::new(),
            description: None,
            weight: 1.0,
            confidence: 1.0,
            importance: MemoryImportance::MEDIUM,
            state: MemoryState::ACTIVE,
            created_at: now,
            updated_at: now,
            accessed_at: now,
            access_count: 0,
            memory_id: None,
            valid_from: None,
            valid_until: None,
        }
    }
}

impl MemoryEdge {
    /// Create a new edge instance.
    ///
    /// Behavior:
    /// \- If `id` is empty, it is initialized by `_generate_id`.
    pub fn new(
        id: String,
        source_id: String,
        target_id: String,
        relation_type: String,
        properties: Option<JsonMap<String, JsonValue>>,
        description: Option<String>,
        weight: Option<f64>,
        confidence: Option<f64>,
        importance: Option<MemoryImportance>,
        state: Option<MemoryState>,
        created_at: Option<DateTime<Utc>>,
        updated_at: Option<DateTime<Utc>>,
        accessed_at: Option<DateTime<Utc>>,
        access_count: Option<i64>,
        memory_id: Option<String>,
        valid_from: Option<DateTime<Utc>>,
        valid_until: Option<DateTime<Utc>>,
    ) -> Self {
        let now = Utc::now();

        let mut edge = MemoryEdge {
            id,
            source_id,
            target_id,
            relation_type,
            properties: properties.unwrap_or_default(),
            description,
            weight: weight.unwrap_or(1.0),
            confidence: confidence.unwrap_or(1.0),
            importance: importance.unwrap_or(MemoryImportance::MEDIUM),
            state: state.unwrap_or(MemoryState::ACTIVE),
            created_at: created_at.unwrap_or(now),
            updated_at: updated_at.unwrap_or(now),
            accessed_at: accessed_at.unwrap_or(now),
            access_count: access_count.unwrap_or(0),
            memory_id,
            valid_from,
            valid_until,
        };

        if edge.id.is_empty() {
            edge.id = edge.generate_id();
        }

        edge
    }

    pub fn init(
        id: String,
        source_id: String,
        target_id: String,
        relation_type: String,
        description: Option<String>,
        weight: Option<f32>,
        confidence: Option<f32>,
        valid_from: Option<DateTime<Utc>>,
        valid_until: Option<DateTime<Utc>>,
        created_at: Option<DateTime<Utc>>,
        properties: Option<JsonMap<String, JsonValue>>,
    ) -> Self {
        let now = Utc::now();

        let mut edge = MemoryEdge {
            id,
            source_id,
            target_id,
            relation_type,
            properties: properties.unwrap_or_default(),
            description,
            weight:  weight.unwrap_or(1.0) as f64,
            confidence: confidence.unwrap_or(1.0) as f64,
            importance: MemoryImportance::MEDIUM,
            state: MemoryState::ACTIVE,
            created_at: created_at.unwrap_or(now),
            updated_at: now,
            accessed_at: now,
            access_count: 0,
            memory_id: None,
            valid_from,
            valid_until,
        };

        if edge.id.is_empty() {
            edge.id = edge.generate_id();
        }

        edge
    }

    /// Generate deterministic ID from endpoints and relation.
    ///
    /// Uses SHA\-256 over `"{source_id}:{relation_type}:{target_id}"` and
    /// keeps the first 16 hex chars.
    fn generate_id(&self) -> String {
        let content = format!(
            "{}:{}:{}",
            self.source_id, self.relation_type, self.target_id
        );
        let mut hasher = Sha256::new();
        hasher.update(content.as_bytes());
        let hash = hasher.finalize();
        hex::encode(&hash[..8])
    }

    /// Create a new edge with updates.
    ///
    /// All fields present in `updates` override the current values.
    /// `updated_at` is always set to the current time.
    pub fn evolve(&self, updates: JsonMap<String, JsonValue>) -> Self {
        let mut base = self.to_dict();

        for (k, v) in updates {
            base.insert(k, v);
        }

        base.insert(
            "updated_at".to_string(),
            JsonValue::String(Utc::now().to_rfc3339()),
        );

        MemoryEdge::from_dict(base)
    }

    /// Strengthen the edge (increase weight and confidence).
    ///
    /// The `factor` multiplies `weight` and `confidence`:
    /// \- `weight` is capped at 10\.0
    /// \- `confidence` is capped at 1\.0
    /// Also updates `accessed_at` and increments `access_count`.
    pub fn strengthen(&self, factor: f64) -> Self {
        let mut updates = JsonMap::new();

        let new_weight = (self.weight * factor).min(10.0);
        let new_confidence = (self.confidence * factor).min(1.0);

        updates.insert(
            "weight".to_string(),
            JsonValue::Number(serde_json::Number::from_f64(new_weight).unwrap()),
        );
        updates.insert(
            "confidence".to_string(),
            JsonValue::Number(serde_json::Number::from_f64(new_confidence).unwrap()),
        );
        updates.insert(
            "accessed_at".to_string(),
            JsonValue::String(Utc::now().to_rfc3339()),
        );
        updates.insert(
            "access_count".to_string(),
            JsonValue::Number(serde_json::Number::from(self.access_count + 1)),
        );

        self.evolve(updates)
    }

    /// Weaken the edge (decay).
    ///
    /// The `factor` multiplies `weight` and is floored at 0\.1.
    pub fn weaken(&self, factor: f64) -> Self {
        let mut updates = JsonMap::new();

        let new_weight = (self.weight * factor).max(0.1);
        updates.insert(
            "weight".to_string(),
            JsonValue::Number(serde_json::Number::from_f64(new_weight).unwrap()),
        );

        self.evolve(updates)
    }

    /// Check if this relationship is valid at a given time.
    ///
    /// Args:
    /// \- `timestamp`: Time to check (defaults to now)
    ///
    /// Returns:
    /// \- `true` if the relationship is valid at the given time
    ///
    /// Example:
    /// ```ignore
    /// // Check if someone was CEO in 2020
    /// edge.is_valid_at(Some(DateTime\<Utc\>::from_utc(...)));
    /// ```
    pub fn is_valid_at(&self, timestamp: Option<DateTime<Utc>>) -> bool {
        let timestamp = timestamp.unwrap_or_else(Utc::now);

        if let Some(valid_from) = self.valid_from {
            if timestamp < valid_from {
                return false;
            }
        }

        if let Some(valid_until) = self.valid_until {
            if timestamp > valid_until {
                return false;
            }
        }

        true
    }

    /// Mark this relationship as superseded (ended).
    ///
    /// Used when a fact changes (e.g., CEO transition).
    /// The relationship is preserved for historical queries.
    ///
    /// Args:
    /// \- `end_time`: When the relationship ended (defaults to now)
    pub fn supersede(&self, end_time: Option<DateTime<Utc>>) -> Self {
        let mut updates = JsonMap::new();
        let end = end_time.unwrap_or_else(Utc::now);

        updates.insert(
            "valid_until".to_string(),
            JsonValue::String(end.to_rfc3339()),
        );

        self.evolve(updates)
    }

    /// Convert to dictionary for storage/serialization.
    ///
    /// Field encoding:
    /// \- `importance`: numeric value (0\-10)
    /// \- `state`: variant name string
    /// \- timestamps: RFC3339 strings
    pub fn to_dict(&self) -> JsonMap<String, JsonValue> {
        let mut map = JsonMap::new();

        map.insert("id".to_string(), JsonValue::String(self.id.clone()));
        map.insert(
            "source_id".to_string(),
            JsonValue::String(self.source_id.clone()),
        );
        map.insert(
            "target_id".to_string(),
            JsonValue::String(self.target_id.clone()),
        );
        map.insert(
            "relation_type".to_string(),
            JsonValue::String(self.relation_type.clone()),
        );
        map.insert(
            "properties".to_string(),
            JsonValue::Object(self.properties.clone()),
        );
        map.insert(
            "description".to_string(),
            match &self.description {
                Some(d) => JsonValue::String(d.clone()),
                None => JsonValue::Null,
            },
        );
        map.insert(
            "weight".to_string(),
            JsonValue::Number(serde_json::Number::from_f64(self.weight).unwrap()),
        );
        map.insert(
            "confidence".to_string(),
            JsonValue::Number(serde_json::Number::from_f64(self.confidence).unwrap()),
        );
        map.insert(
            "importance".to_string(),
            JsonValue::Number(serde_json::Number::from(self.importance.value())),
        );
        map.insert(
            "state".to_string(),
            JsonValue::String(format!("{:?}", self.state)),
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
            "accessed_at".to_string(),
            JsonValue::String(self.accessed_at.to_rfc3339()),
        );
        map.insert(
            "access_count".to_string(),
            JsonValue::Number(serde_json::Number::from(self.access_count)),
        );
        map.insert(
            "memory_id".to_string(),
            match &self.memory_id {
                Some(m) => JsonValue::String(m.clone()),
                None => JsonValue::Null,
            },
        );
        map.insert(
            "valid_from".to_string(),
            match &self.valid_from {
                Some(dt) => JsonValue::String(dt.to_rfc3339()),
                None => JsonValue::Null,
            },
        );
        map.insert(
            "valid_until".to_string(),
            match &self.valid_until {
                Some(dt) => JsonValue::String(dt.to_rfc3339()),
                None => JsonValue::Null,
            },
        );

        map
    }

    /// Create from dictionary.
    ///
    /// Expects the same keys as produced by `to_dict`.
    pub fn from_dict(data: JsonMap<String, JsonValue>) -> Self {
        fn get_string(map: &JsonMap<String, JsonValue>, key: &str) -> Option<String> {
            map.get(key).and_then(|v| v.as_str().map(|s| s.to_string()))
        }

        fn get_f64(map: &JsonMap<String, JsonValue>, key: &str) -> Option<f64> {
            map.get(key).and_then(|v| v.as_f64())
        }

        fn get_i64(map: &JsonMap<String, JsonValue>, key: &str) -> Option<i64> {
            map.get(key).and_then(|v| v.as_i64())
        }

        fn get_timestamp(map: &JsonMap<String, JsonValue>, key: &str) -> Option<DateTime<Utc>> {
            map.get(key)
                .and_then(|v| v.as_str())
                .and_then(|s| DateTime::parse_from_rfc3339(s).ok())
                .map(|dt| dt.with_timezone(&Utc))
        }

        let id = get_string(&data, "id").unwrap_or_default();
        let source_id = get_string(&data, "source_id").unwrap_or_default();
        let target_id = get_string(&data, "target_id").unwrap_or_default();
        let relation_type = get_string(&data, "relation_type").unwrap_or_default();

        let properties = match data.get("properties") {
            Some(JsonValue::Object(o)) => o.clone(),
            _ => JsonMap::new(),
        };

        let description = get_string(&data, "description");

        let weight = get_f64(&data, "weight").unwrap_or(1.0);
        let confidence = get_f64(&data, "confidence").unwrap_or(1.0);

        let importance_val = get_i64(&data, "importance").unwrap_or(5);
        let importance =
            MemoryImportance::try_from(importance_val as u8).unwrap_or(MemoryImportance::MEDIUM);

        let state_str = get_string(&data, "state").unwrap_or_else(|| "ACTIVE".to_string());
        let state = match state_str.as_str() {
            "CONSOLIDATING" => MemoryState::CONSOLIDATING,
            "DECAYING" => MemoryState::DECAYING,
            "ARCHIVED" => MemoryState::ARCHIVED,
            "DELETED" => MemoryState::DELETED,
            _ => MemoryState::ACTIVE,
        };

        let created_at = get_timestamp(&data, "created_at").unwrap_or_else(Utc::now);
        let updated_at = get_timestamp(&data, "updated_at").unwrap_or_else(Utc::now);
        let accessed_at = get_timestamp(&data, "accessed_at").unwrap_or_else(Utc::now);

        let access_count = get_i64(&data, "access_count").unwrap_or(0);

        let memory_id = get_string(&data, "memory_id");
        let valid_from = get_timestamp(&data, "valid_from");
        let valid_until = get_timestamp(&data, "valid_until");

        let mut edge = MemoryEdge {
            id,
            source_id,
            target_id,
            relation_type,
            properties,
            description,
            weight,
            confidence,
            importance,
            state,
            created_at,
            updated_at,
            accessed_at,
            access_count,
            memory_id,
            valid_from,
            valid_until,
        };

        if edge.id.is_empty() {
            edge.id = edge.generate_id();
        }

        edge
    }
}
