use chrono::{DateTime, Utc};
use serde::{Deserialize, Serialize};
use serde_json::{Map as JsonMap, Value as JsonValue};
use std::collections::HashMap;
use uuid::Uuid;

use crate::types::cluster::MemoryCluster;
use crate::types::edge::MemoryEdge;
pub(crate) use crate::types::enums::{MemoryImportance, MemoryState};
use crate::types::node::MemoryNode;

/// Memory \- Container for the knowledge graph.
///
/// A complete memory unit containing nodes, edges, and clusters.
///
/// This is the primary unit of storage and retrieval in GraphMem.
#[derive(Clone, Debug, Serialize, Deserialize)]
pub struct Memory {
    /// Unique identifier of this memory.
    ///
    /// Defaults to a randomly generated UUID.
    pub id: String,

    /// Optional human\-readable name of this memory.
    pub name: Option<String>,

    /// Optional description of this memory.
    pub description: Option<String>,

    /// Nodes contained in this memory, keyed by id.
    pub nodes: HashMap<String, MemoryNode>,

    /// Edges contained in this memory, keyed by id.
    pub edges: HashMap<String, MemoryEdge>,

    /// Clusters contained in this memory, keyed by id.
    pub clusters: HashMap<i32, MemoryCluster>,

    /// Arbitrary metadata associated with this memory.
    pub metadata: JsonMap<String, JsonValue>,

    /// Importance of this memory.
    pub importance: MemoryImportance,

    /// Lifecycle state of this memory.
    ///
    /// Default is `MemoryState::ACTIVE`.
    pub state: MemoryState,

    /// Timestamp when this memory was created.
    pub created_at: DateTime<Utc>,

    /// Timestamp when this memory was last updated.
    pub updated_at: DateTime<Utc>,

    /// Version counter for tracking evolution.
    pub version: i32,

    /// Optional parent id for tracking evolution lineage.
    pub parent_id: Option<String>,
}

impl Memory {
    /// Convenience constructor used by tests: `Memory::new(Some("id".to_string()))`
    pub fn init(id: Option<String>) -> Self {
        Memory::new(
            id, None, // name
            None, // description
            None, // importance
            None, // state
            None, // metadata
            None, // parent_id
        )
    }
    /// Create a new memory instance.
    ///
    /// If `id` is empty, a random UUID is generated.
    pub fn new(
        id: Option<String>,
        name: Option<String>,
        description: Option<String>,
        importance: Option<MemoryImportance>,
        state: Option<MemoryState>,
        metadata: Option<JsonMap<String, JsonValue>>,
        parent_id: Option<String>,
    ) -> Self {
        let now = Utc::now();

        let id_val = id.unwrap_or_else(|| Uuid::new_v4().to_string());
        let importance_val = importance.unwrap_or(MemoryImportance::MEDIUM);
        let state_val = state.unwrap_or(MemoryState::ACTIVE);

        Memory {
            id: id_val,
            name,
            description,
            nodes: HashMap::new(),
            edges: HashMap::new(),
            clusters: HashMap::new(),
            metadata: metadata.unwrap_or_default(),
            importance: importance_val,
            state: state_val,
            created_at: now,
            updated_at: now,
            version: 1,
            parent_id,
        }
    }

    /// Number of nodes in this memory.
    pub fn node_count(&self) -> i32 {
        self.nodes.len() as i32
    }

    /// Number of edges in this memory.
    pub fn edge_count(&self) -> i32 {
        self.edges.len() as i32
    }

    /// Number of clusters in this memory.
    pub fn cluster_count(&self) -> i32 {
        self.clusters.len() as i32
    }

    /// Add a node to this memory.
    ///
    /// Sets `node.memory_id` to this memory id and updates `updated_at`.
    pub fn add_node(&mut self, mut node: MemoryNode) {
        node.memory_id = Some(self.id.clone());
        self.nodes.insert(node.id.clone(), node);
        self.updated_at = Utc::now();
    }

    /// Add an edge to this memory.
    ///
    /// Sets `edge.memory_id` to this memory id and updates `updated_at`.
    pub fn add_edge(&mut self, mut edge: MemoryEdge) {
        edge.memory_id = Some(self.id.clone());
        self.edges.insert(edge.id.clone(), edge);
        self.updated_at = Utc::now();
    }

    /// Add a cluster to this memory.
    ///
    /// Sets `cluster.memory_id` to this memory id and updates `updated_at`.
    pub fn add_cluster(&mut self, mut cluster: MemoryCluster) {
        cluster.memory_id = Some(self.id.clone());
        let id = cluster.id;
        self.clusters.insert(id, cluster);
        self.updated_at = Utc::now();
    }

    /// Convert to dictionary for storage/serialization.
    pub fn to_dict(&self) -> JsonMap<String, JsonValue> {
        let mut map = JsonMap::new();

        map.insert("id".to_string(), JsonValue::String(self.id.clone()));

        map.insert(
            "name".to_string(),
            match &self.name {
                Some(v) => JsonValue::String(v.clone()),
                None => JsonValue::Null,
            },
        );

        map.insert(
            "description".to_string(),
            match &self.description {
                Some(v) => JsonValue::String(v.clone()),
                None => JsonValue::Null,
            },
        );

        // nodes: dict of id -> node\_dict
        let mut nodes_obj = JsonMap::new();
        for (id, node) in &self.nodes {
            nodes_obj.insert(id.clone(), JsonValue::Object(node.to_dict()));
        }
        map.insert("nodes".to_string(), JsonValue::Object(nodes_obj));

        // edges: dict of id -> edge\_dict
        let mut edges_obj = JsonMap::new();
        for (id, edge) in &self.edges {
            edges_obj.insert(id.clone(), JsonValue::Object(edge.to_dict()));
        }
        map.insert("edges".to_string(), JsonValue::Object(edges_obj));

        // clusters: dict of id -> cluster\_dict
        let mut clusters_obj = JsonMap::new();
        for (id, cluster) in &self.clusters {
            clusters_obj.insert(id.to_string(), JsonValue::Object(cluster.to_dict()));
        }
        map.insert("clusters".to_string(), JsonValue::Object(clusters_obj));

        map.insert(
            "metadata".to_string(),
            JsonValue::Object(self.metadata.clone()),
        );

        map.insert(
            "importance".to_string(),
            JsonValue::Number((self.importance as u8).into()),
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
            "version".to_string(),
            JsonValue::Number(self.version.into()),
        );

        map.insert(
            "parent_id".to_string(),
            match &self.parent_id {
                Some(v) => JsonValue::String(v.clone()),
                None => JsonValue::Null,
            },
        );

        map
    }

    /// Create memory from dictionary.
    ///
    /// Expects the same keys as produced by `to_dict`.
    pub fn from_dict(data: JsonMap<String, JsonValue>) -> Self {
        fn get_string(map: &JsonMap<String, JsonValue>, key: &str) -> Option<String> {
            map.get(key).and_then(|v| v.as_str().map(|s| s.to_string()))
        }

        fn get_i32(map: &JsonMap<String, JsonValue>, key: &str) -> Option<i32> {
            map.get(key).and_then(|v| v.as_i64()).map(|v| v as i32)
        }

        fn get_timestamp(map: &JsonMap<String, JsonValue>, key: &str) -> Option<DateTime<Utc>> {
            map.get(key)
                .and_then(|v| v.as_str())
                .and_then(|s| DateTime::parse_from_rfc3339(s).ok())
                .map(|dt| dt.with_timezone(&Utc))
        }

        let id = get_string(&data, "id").unwrap_or_else(|| Uuid::new_v4().to_string());
        let name = get_string(&data, "name");
        let description = get_string(&data, "description");

        let metadata = match data.get("metadata") {
            Some(JsonValue::Object(obj)) => obj.clone(),
            _ => JsonMap::new(),
        };

        let importance_val = data
            .get("importance")
            .and_then(|v| v.as_i64())
            .unwrap_or(MemoryImportance::MEDIUM as i64);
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

        // nodes
        let mut nodes: HashMap<String, MemoryNode> = HashMap::new();
        if let Some(JsonValue::Object(obj)) = data.get("nodes") {
            for (id_key, val) in obj {
                if let JsonValue::Object(node_obj) = val {
                    let node = MemoryNode::from_dict(node_obj.clone());
                    nodes.insert(id_key.clone(), node);
                }
            }
        }

        // edges
        let mut edges: HashMap<String, MemoryEdge> = HashMap::new();
        if let Some(JsonValue::Object(obj)) = data.get("edges") {
            for (id_key, val) in obj {
                if let JsonValue::Object(edge_obj) = val {
                    let edge = MemoryEdge::from_dict(edge_obj.clone());
                    edges.insert(id_key.clone(), edge);
                }
            }
        }

        // clusters
        let mut clusters: HashMap<i32, MemoryCluster> = HashMap::new();
        if let Some(JsonValue::Object(obj)) = data.get("clusters") {
            for (id_key, val) in obj {
                if let JsonValue::Object(cluster_obj) = val {
                    if let Ok(parsed_id) = id_key.parse::<i32>() {
                        let cluster = MemoryCluster::from_dict(cluster_obj.clone());
                        clusters.insert(parsed_id, cluster);
                    }
                }
            }
        }

        let created_at = get_timestamp(&data, "created_at").unwrap_or_else(Utc::now);
        let updated_at = get_timestamp(&data, "updated_at").unwrap_or_else(Utc::now);

        let version = get_i32(&data, "version").unwrap_or(1);
        let parent_id = get_string(&data, "parent_id");

        Memory {
            id,
            name,
            description,
            nodes,
            edges,
            clusters,
            metadata,
            importance,
            state,
            created_at,
            updated_at,
            version,
            parent_id,
        }
    }
    /// Get a reference to a node by id.
    pub fn get_node(&self, id: &str) -> Option<&MemoryNode> {
        self.nodes.get(id)
    }

    /// Get neighbor node ids for a given source node id.
    ///
    /// Neighbors are all target ids of edges whose `source_id` matches `node_id`.
    pub fn get_neighbors(&self, node_id: &str) -> Vec<String> {
        self.edges
            .values()
            .filter(|edge| edge.source_id == node_id)
            .map(|edge| edge.target_id.clone())
            .collect()
    }
}
