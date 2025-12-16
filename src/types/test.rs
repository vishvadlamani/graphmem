#[cfg(test)]
mod tests {
    mod memory_node_tests {
        use crate::types::enums::{MemoryImportance, MemoryState};
        use crate::types::node::MemoryNode;
        use serde_json::{Map as JsonMap, Value as JsonValue, json};

        #[test]
        fn test_create_node() {
            let node = MemoryNode {
                id: "test-1".to_string(),
                name: "Test Entity".to_string(),
                entity_type: "Person".to_string(),
                ..Default::default()
            };

            assert_eq!(node.id.as_str(), "test-1");
            assert_eq!(node.name, "Test Entity");
            assert_eq!(node.entity_type, "Person");
            assert_eq!(node.importance, MemoryImportance::MEDIUM);
            assert_eq!(node.state, MemoryState::ACTIVE);
        }

        #[test]
        fn test_node_evolve() {
            let node = MemoryNode {
                id: "test-1".to_string(),
                name: "Test Entity".to_string(),
                entity_type: "Person".to_string(),
                ..Default::default()
            };

            let mut updates: JsonMap<String, JsonValue> = JsonMap::new();
            updates.insert(
                "importance".to_string(),
                json!(MemoryImportance::HIGH), // assuming it is `Serialize`
            );

            let evolved = node.evolve(updates);

            assert_eq!(evolved.importance, MemoryImportance::HIGH);
            assert_eq!(evolved.name.as_str(), "Test Entity");
            assert!(evolved.updated_at > node.updated_at);
        }

        #[test]
        fn test_node_serialization() {
            let mut aliases = std::collections::HashSet::new();
            aliases.insert("Test".to_string());
            aliases.insert("Entity".to_string());

            let node = MemoryNode {
                id: "test-1".to_string(),
                name: "Test Entity".to_string(),
                entity_type: "Person".to_string(),
                aliases,
                ..Default::default()
            };

            let data = node.to_dict();
            let restored = MemoryNode::from_dict(data);

            assert_eq!(restored.id, node.id);
            assert_eq!(restored.name, node.name);
            assert_eq!(restored.aliases, node.aliases);
        }
    }

    mod memory_edge_tests {
        use crate::types::edge::MemoryEdge;
        use chrono::{DateTime, NaiveDate, NaiveDateTime, Utc};
        fn dt(y: i32, m: u32, d: u32, h: u32, min: u32, s: u32) -> DateTime<Utc> {
            let date = NaiveDate::from_ymd_opt(y, m, d).unwrap();
            let time =
                NaiveDateTime::new(date, chrono::NaiveTime::from_hms_opt(h, min, s).unwrap());
            DateTime::<Utc>::from_naive_utc_and_offset(time, Utc)
        }

        #[test]
        fn test_create_edge() {
            let edge = MemoryEdge {
                id: "edge-1".to_string(),
                source_id: "node-1".to_string(),
                target_id: "node-2".to_string(),
                relation_type: "works_at".to_string(),
                ..Default::default()
            };

            assert_eq!(edge.id.as_str(), "edge-1");
            assert_eq!(edge.relation_type, "works_at");
            assert_eq!(edge.weight, 1.0);
            assert_eq!(edge.confidence, 1.0);
        }

        #[test]
        fn test_temporal_validity() {
            let valid_from = dt(2020, 1, 1, 0, 0, 0);
            let valid_until = dt(2023, 12, 31, 23, 59, 59);

            let edge = MemoryEdge {
                id: "edge-1".to_string(),
                source_id: "node-1".to_string(),
                target_id: "node-2".to_string(),
                relation_type: "ceo_of".to_string(),
                valid_from: Some(valid_from),
                valid_until: Some(valid_until),
                ..Default::default()
            };

            let t1 = dt(2022, 6, 15, 0, 0, 0);
            let t2 = dt(2019, 1, 1, 0, 0, 0);
            let t3 = dt(2024, 1, 1, 0, 0, 0);

            assert!(edge.is_valid_at(Some(t1)));
            assert!(!edge.is_valid_at(Some(t2)));
            assert!(!edge.is_valid_at(Some(t3)));
        }

        #[test]
        fn test_strengthen() {
            let edge = MemoryEdge {
                id: "edge-1".to_string(),
                source_id: "node-1".to_string(),
                target_id: "node-2".to_string(),
                relation_type: "related_to".to_string(),
                weight: 1.0,
                ..Default::default()
            };

            let strengthened = edge.strengthen(1.5);

            assert_eq!(strengthened.weight, 1.5);
            assert_eq!(strengthened.access_count, 1);
        }
    }

    mod memory_tests {
        use crate::types::edge::MemoryEdge;
        use crate::types::memory::Memory;
        use crate::types::node::MemoryNode;

        #[test]
        fn test_create_memory() {
            let memory = Memory::init(Some("mem-1".to_string()));

            assert_eq!(memory.id.as_str(), "mem-1");
            assert_eq!(memory.node_count(), 0);
            assert_eq!(memory.edge_count(), 0);
        }

        #[test]
        fn test_add_nodes_and_edges() {
            let mut memory = Memory::init(Some("mem-1".to_string()));

            let node1 = MemoryNode {
                id: "n1".to_string(),
                name: "Node 1".to_string(),
                entity_type: "Entity".to_string(),
                ..Default::default()
            };
            let node2 = MemoryNode {
                id: "n2".to_string(),
                name: "Node 2".to_string(),
                entity_type: "Entity".to_string(),
                ..Default::default()
            };
            let edge = MemoryEdge {
                id: "e1".to_string(),
                source_id: "n1".to_string(),
                target_id: "n2".to_string(),
                relation_type: "related".to_string(),
                ..Default::default()
            };

            memory.add_node(node1);
            memory.add_node(node2);
            memory.add_edge(edge);

            assert_eq!(memory.node_count(), 2);
            assert_eq!(memory.edge_count(), 1);
            assert!(memory.get_node("n1").is_some());
        }

        #[test]
        fn test_get_neighbors() {
            let mut memory = Memory::init(Some("mem-1".to_string()));

            let node1 = MemoryNode {
                id: "n1".to_string(),
                name: "Node 1".to_string(),
                entity_type: "Entity".to_string(),
                ..Default::default()
            };
            let node2 = MemoryNode {
                id: "n2".to_string(),
                name: "Node 2".to_string(),
                entity_type: "Entity".to_string(),
                ..Default::default()
            };
            let node3 = MemoryNode {
                id: "n3".to_string(),
                name: "Node 3".to_string(),
                entity_type: "Entity".to_string(),
                ..Default::default()
            };

            memory.add_node(node1);
            memory.add_node(node2);
            memory.add_node(node3);

            let e1 = MemoryEdge {
                id: "e1".to_string(),
                source_id: "n1".to_string(),
                target_id: "n2".to_string(),
                relation_type: "rel".to_string(),
                ..Default::default()
            };
            let e2 = MemoryEdge {
                id: "e2".to_string(),
                source_id: "n1".to_string(),
                target_id: "n3".to_string(),
                relation_type: "rel".to_string(),
                ..Default::default()
            };

            memory.add_edge(e1);
            memory.add_edge(e2);

            let neighbors = memory.get_neighbors("n1");

            assert_eq!(neighbors.len(), 2);
            assert!(neighbors.contains(&"n2".to_string()));
            assert!(neighbors.contains(&"n3".to_string()));
        }
    }
}
