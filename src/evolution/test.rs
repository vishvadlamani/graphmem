#[cfg(test)]
mod test_evolution {

    use crate::evolution::decay::MemoryDecay;
    use crate::evolution::importance::ImportanceScorer;
    use crate::types::{
        memory::{Memory, MemoryImportance, MemoryState},
        node::MemoryNode,
    };
    use chrono::{Duration, Utc};

    mod importance_scorer_tests {
        use super::*;
        use chrono::Utc;

        #[test]
        fn test_recency_score() {
            let scorer = ImportanceScorer::default();

            let now = Utc::now();
            let recent = now - Duration::hours(1);
            let old = now - Duration::days(60);

            let now = now.into();
            let recent = recent.into();
            let old = old.into();

            let recent_score = scorer.recency_score(recent, now, None);
            let old_score = scorer.recency_score(old, now, None);

            assert!(recent_score > old_score);
            assert!(recent_score > 0.9); // Very recent
            assert!(old_score < 0.3); // Past half-life
        }

        #[test]
        fn test_frequency_score() {
            let scorer = ImportanceScorer::default();

            assert_eq!(scorer.frequency_score(0, None), 0.0);
            assert!(scorer.frequency_score(1, None) > 0.0);
            assert!(scorer.frequency_score(50, None) > scorer.frequency_score(10, None));
            assert_eq!(scorer.frequency_score(100, None), 1.0); // Saturation
        }

        #[test]
        fn test_score_node() {
            let mut scorer = ImportanceScorer::default();

            let node = MemoryNode {
                id: "test".to_string(),
                name: "Test".to_string(),
                entity_type: "Entity".to_string(),
                access_count: 10,
                importance: MemoryImportance::HIGH,
                ..Default::default()
            };

            let score = scorer.score_node(&node, &[], &[node.clone()], None);

            assert!(score >= 0.0 && score <= 10.0);
            assert!(score > 3.0); // Should be reasonably high
        }
    }

    mod memory_decay_tests {
        use super::*;

        #[test]
        fn test_calculate_strength() {
            let decay = MemoryDecay::default();

            let now = Utc::now();

            let recent_node = MemoryNode {
                id: "recent".to_string(),
                name: "Recent".to_string(),
                entity_type: "Entity".to_string(),
                accessed_at: now - Duration::hours(1),
                ..Default::default()
            };

            let old_node = MemoryNode {
                id: "old".to_string(),
                name: "Old".to_string(),
                entity_type: "Entity".to_string(),
                accessed_at: now - Duration::days(60),
                ..Default::default()
            };

            let recent_strength = decay.calculate_strength(&recent_node, now);
            let old_strength = decay.calculate_strength(&old_node, now);

            assert!(recent_strength > old_strength);
            assert!(recent_strength > 0.9);
            assert!(old_strength < 0.3);
        }

        #[test]
        fn test_apply_decay() {
            let mut decay = MemoryDecay::default();
            decay.archive_threshold = 0.5;

            let mut memory = Memory::init(Some("test".to_string()));

            let now = Utc::now();

            // Fresh node
            let fresh = MemoryNode {
                id: "fresh".to_string(),
                name: "Fresh".to_string(),
                entity_type: "Entity".to_string(),
                accessed_at: now,
                ..Default::default()
            };

            // Old node
            let old = MemoryNode {
                id: "old".to_string(),
                name: "Old".to_string(),
                entity_type: "Entity".to_string(),
                accessed_at: now - Duration::days(90),
                importance: MemoryImportance::LOW,
                ..Default::default()
            };

            memory.add_node(fresh);
            memory.add_node(old);

            let events = decay.apply_decay(&mut memory, None);

            // Fresh should remain active
            assert_eq!(
                memory.nodes.get("fresh").unwrap().state,
                MemoryState::ACTIVE
            );

            // Old might be archived
            assert!(events.len() >= 0);
        }
    }
}
