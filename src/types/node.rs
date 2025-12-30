// rust
use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use serde_json::{Map as JsonMap, Value as JsonValue};
use sha2::{Digest, Sha256};
use std::collections::HashSet;

use crate::types::enums::{MemoryImportance, MemoryState};

/// A node in the memory graph representing an entity.
///
/// Nodes are immutable after creation to ensure graph integrity.
/// Use `MemoryNode::evolve` to create updated versions.
///
/// Multi-Tenant Isolation:
///   - `user_id`: Identifies the user/tenant (required for isolation)
///   - `memory_id`: Identifies the specific memory session within a user
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct MemoryNode {
    /// Unique identifier of the node.
    ///
    /// When empty during construction, it is initialized from a deterministic
    /// hash of `name` and `entity_type`.
    pub id: String,

    /// Human-readable name of the entity.
    pub name: String,

    /// Type/category of the entity (e.g., `person`, `organization`).
    pub entity_type: String,

    /// Arbitrary key/value properties.
    pub properties: JsonMap<String, JsonValue>,

    /// Optional human-readable description.
    pub description: Option<String>,

    /// Canonical, normalized name for the entity.
    ///
    /// When not provided during construction, it is set to `name`.
    pub canonical_name: Option<String>,

    /// Set of alternative surface forms / aliases for the entity.
    ///
    /// The `name` is automatically added to this set if non-empty.
    pub aliases: HashSet<String>,

    /// Optional embedding vector representing the entity in a vector space.
    pub embedding: Option<Vec<f32>>,

    /// Importance level used for prioritization and decay.
    pub importance: MemoryImportance,

    /// Lifecycle state of the node.
    pub state: MemoryState,

    /// Timestamp when the node was created.
    pub created_at: DateTime<Utc>,

    /// Timestamp of the last update.
    pub updated_at: DateTime<Utc>,

    /// Timestamp of the last access.
    pub accessed_at: DateTime<Utc>,

    /// Number of times this node has been accessed.
    pub access_count: i64,

    /// User/tenant isolation.
    pub user_id: Option<String>,

    /// Memory session reference.
    pub memory_id: Option<String>,
}

impl Default for MemoryNode {
    fn default() -> Self {
        let now: DateTime<Utc> = Utc::now();

        MemoryNode {
            id: String::new(),
            name: String::new(),
            entity_type: String::new(),
            properties: JsonMap::<String, JsonValue>::new(),
            description: None,
            canonical_name: None,
            aliases: HashSet::new(),
            embedding: None,
            importance: MemoryImportance::MEDIUM,
            state: MemoryState::ACTIVE,
            created_at: now,
            updated_at: now,
            accessed_at: now,
            access_count: 0,
            user_id: None,
            memory_id: None,
        }
    }
}

impl MemoryNode {
    /// Create a new instance.
    ///
    /// Behavior:
    /// - If `id` is empty, it is initialized by `_generate_id`.
    /// - If `canonical_name` is `None`, it is set to `name`.
    /// - `aliases` is extended to contain `name` if `name` is not empty.
    pub fn new(
        id: String,
        name: String,
        entity_type: String,
        properties: Option<JsonMap<String, JsonValue>>,
        description: Option<String>,
        canonical_name: Option<String>,
        aliases: Option<HashSet<String>>,
        embedding: Option<Vec<f32>>,
        importance: Option<MemoryImportance>,
        state: Option<MemoryState>,
        created_at: Option<DateTime<Utc>>,
        updated_at: Option<DateTime<Utc>>,
        accessed_at: Option<DateTime<Utc>>,
        access_count: Option<i64>,
        user_id: Option<String>,
        memory_id: Option<String>,
    ) -> Self {
        let now = Utc::now();

        let mut aliases_set = aliases.unwrap_or_default();
        if !name.is_empty() {
            aliases_set.insert(name.clone());
        }

        let mut node = MemoryNode {
            id,
            name: name.clone(),
            entity_type,
            properties: properties.unwrap_or_default(),
            description,
            canonical_name,
            aliases: aliases_set,
            embedding,
            importance: importance.unwrap_or(MemoryImportance::MEDIUM),
            state: state.unwrap_or(MemoryState::ACTIVE),
            created_at: created_at.unwrap_or(now),
            updated_at: updated_at.unwrap_or(now),
            accessed_at: accessed_at.unwrap_or(now),
            access_count: access_count.unwrap_or(0),
            user_id,
            memory_id,
        };

        if node.id.is_empty() {
            node.id = node.generate_id();
        }
        if node.canonical_name.is_none() {
            node.canonical_name = Some(node.name.clone());
        }

        node
    }

    pub fn init(
        id: String,
        user_id: Option<String>,
        name: String,
        entity_type: String,
        description: Option<String>,
        importance: Option<MemoryImportance>,
        access_count: Option<i64>,
        accessed_at: Option<String>,
        created_at: Option<String>,
        embedding: Option<Vec<f32>>,
        properties: Option<JsonMap<String, JsonValue>>,
    ) -> Self {
        let created_at_dt = created_at
            .and_then(|s| DateTime::parse_from_rfc3339(&s).ok())
            .map(|dt| dt.with_timezone(&Utc));

        let accessed_at_dt = accessed_at
            .and_then(|s| DateTime::parse_from_rfc3339(&s).ok())
            .map(|dt| dt.with_timezone(&Utc));

        MemoryNode::new(
            id,
            name,
            entity_type,
            properties,
            description,
            None,
            None,
            embedding,
            importance,
            None,
            created_at_dt,
            None,
            accessed_at_dt,
            access_count,
            user_id,
            None,
        )
    }

    /// Generate deterministic ID from name and type.
    ///
    /// Uses SHA-256 over `"{name}:{entity_type}"` and keeps the first 16 hex chars.
    fn generate_id(&self) -> String {
        let content = format!("{}:{}", self.name, self.entity_type);
        let mut hasher = Sha256::new();
        hasher.update(content.as_bytes());
        let hash = hasher.finalize();
        hex::encode(&hash[..8])
    }

    /// Create a new node with updates, preserving history.
    ///
    /// All fields in `updates` replace corresponding fields in `self`.
    /// `updated_at` is always set to the current time.
    ///
    /// Example:
    /// `let updated = node.evolve(serde_json::json!({"description": "new"}));`
    pub fn evolve(&self, updates: JsonMap<String, JsonValue>) -> Self {
        // Start from current fields as JSON, then apply updates, then rebuild.
        let mut base = self.to_dict();

        for (k, v) in updates {
            base.insert(k, v);
        }

        // Ensure updated_at is now
        base.insert(
            "updated_at".to_string(),
            JsonValue::String(Utc::now().to_rfc3339()),
        );

        MemoryNode::from_dict(base)
    }

    /// Record that this node was accessed.
    ///
    /// Returns a new instance with:
    /// - `accessed_at` set to now
    /// - `access_count` incremented by 1
    pub fn record_access(&self) -> Self {
        let mut updates = JsonMap::new();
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

    /// Convert to dictionary for storage/serialization.
    ///
    /// Field encoding:
    /// - `importance`: numeric value (0-10)
    /// - `state`: variant name string
    /// - timestamps: RFC3339 strings
    pub fn to_dict(&self) -> JsonMap<String, JsonValue> {
        let mut map = JsonMap::new();

        map.insert("id".to_string(), JsonValue::String(self.id.clone()));
        map.insert("name".to_string(), JsonValue::String(self.name.clone()));
        map.insert(
            "entity_type".to_string(),
            JsonValue::String(self.entity_type.clone()),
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
            "canonical_name".to_string(),
            match &self.canonical_name {
                Some(c) => JsonValue::String(c.clone()),
                None => JsonValue::Null,
            },
        );
        map.insert(
            "aliases".to_string(),
            JsonValue::Array(
                self.aliases
                    .iter()
                    .cloned()
                    .map(JsonValue::String)
                    .collect(),
            ),
        );
        map.insert(
            "embedding".to_string(),
            match &self.embedding {
                Some(vec) => JsonValue::Array(
                    vec.iter()
                        .map(|v| {
                            JsonValue::Number(serde_json::Number::from_f64(*v as f64).unwrap())
                        })
                        .collect(),
                ),
                None => JsonValue::Null,
            },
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
            "user_id".to_string(),
            match &self.user_id {
                Some(u) => JsonValue::String(u.clone()),
                None => JsonValue::Null,
            },
        );
        map.insert(
            "memory_id".to_string(),
            match &self.memory_id {
                Some(m) => JsonValue::String(m.clone()),
                None => JsonValue::Null,
            },
        );

        map
    }

    /// Create a node from a dictionary representation.
    ///
    /// Expects the same keys as produced by `to_dict`.
    pub fn from_dict(data: JsonMap<String, JsonValue>) -> Self {
        // Helper to read string field
        fn get_string(map: &JsonMap<String, JsonValue>, key: &str) -> Option<String> {
            map.get(key).and_then(|v| v.as_str().map(|s| s.to_string()))
        }

        fn get_i64(map: &JsonMap<String, JsonValue>, key: &str) -> Option<i64> {
            map.get(key).and_then(|v| v.as_i64())
        }

        fn get_f32_vec(map: &JsonMap<String, JsonValue>, key: &str) -> Option<Vec<f32>> {
            map.get(key).and_then(|v| {
                v.as_array().map(|arr| {
                    arr.iter()
                        .filter_map(|x| x.as_f64().map(|f| f as f32))
                        .collect()
                })
            })
        }

        fn get_timestamp(map: &JsonMap<String, JsonValue>, key: &str) -> Option<DateTime<Utc>> {
            map.get(key)
                .and_then(|v| v.as_str())
                .and_then(|s| DateTime::parse_from_rfc3339(s).ok())
                .map(|dt| dt.with_timezone(&Utc))
        }

        fn get_aliases(map: &JsonMap<String, JsonValue>, key: &str) -> HashSet<String> {
            match map.get(key) {
                Some(JsonValue::Array(arr)) => arr
                    .iter()
                    .filter_map(|v| v.as_str().map(|s| s.to_string()))
                    .collect(),
                _ => HashSet::new(),
            }
        }

        let id = get_string(&data, "id").unwrap_or_default();
        let name = get_string(&data, "name").unwrap_or_default();
        let entity_type = get_string(&data, "entity_type").unwrap_or_default();

        let properties = match data.get("properties") {
            Some(JsonValue::Object(o)) => o.clone(),
            _ => JsonMap::new(),
        };

        let description = get_string(&data, "description");
        let canonical_name = get_string(&data, "canonical_name");
        let aliases = get_aliases(&data, "aliases");

        let embedding = get_f32_vec(&data, "embedding");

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

        let user_id = get_string(&data, "user_id");
        let memory_id = get_string(&data, "memory_id");

        let mut node = MemoryNode {
            id,
            name: name.clone(),
            entity_type,
            properties,
            description,
            canonical_name,
            aliases,
            embedding,
            importance,
            state,
            created_at,
            updated_at,
            accessed_at,
            access_count,
            user_id,
            memory_id,
        };

        if node.id.is_empty() {
            node.id = node.generate_id();
        }
        if node.canonical_name.is_none() {
            node.canonical_name = Some(node.name.clone());
        }

        node
    }
}
