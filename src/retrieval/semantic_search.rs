/// Semantic search engine for memory retrieval.
///
/// Features:
/// \- Embedding\-based similarity search
/// \- Hybrid search \[semantic \+ keyword\/alias\]
/// \- Evolution\-aware ranking \[importance, recency, access count\]
/// \- Filtered search with metadata
///
/// This component uses pure vector operations for similarity scoring
/// and supports hybrid ranking that combines semantic similarity with:
/// \- Alias matches
/// \- Canonical name and node name matches
/// \- Time\-decayed recency scores
/// \- Access frequency boosts
///
/// The search index is kept in memory and maps node IDs to embedding
/// vectors, along with a lookup map to retrieve full `MemoryNode`
/// instances for scoring and filtering.
use std::collections::{HashMap, HashSet};
use std::f32;

use crate::adapters::embeddings::EmbeddingAdapter;
use crate::types::{
    memory::{MemoryImportance, MemoryState},
    node::MemoryNode,
};
use chrono::{DateTime, Utc};

pub struct SemanticSearch {
    /// Optional embedding provider used to generate embeddings from text
    /// queries and to index nodes that do not yet have embeddings.
    pub embedding_adapter: Option<Box<dyn EmbeddingAdapter>>,

    /// Default number of results to return for search operations when
    /// `top_k` is not explicitly provided.
    pub top_k: usize,

    /// Minimum similarity threshold applied to the effective similarity
    /// (semantic similarity plus alias boosts) before a node is considered
    /// for ranking and scoring.
    pub min_similarity: f32,

    /// In\-memory index mapping node IDs to their embedding vectors.
    /// This is the core data structure used for vector similarity search.
    _index: HashMap<String, Vec<f32>>,

    /// Lookup map from node IDs to full `MemoryNode` instances. This is
    /// used for scoring (importance, recency, access count) and for
    /// applying metadata filters during search.
    _node_lookup: HashMap<String, MemoryNode>,
}

impl SemanticSearch {
    /// Initialize semantic search.
    ///
    /// # Arguments
    ///
    /// * `embedding_adapter` \- Optional embedding provider used to generate
    ///   embeddings for text queries and nodes missing embeddings.
    /// * `top_k` \- Default number of results returned by search operations
    ///   when a value is not explicitly supplied. Defaults to `10`.
    /// * `min_similarity` \- Minimum effective similarity threshold that
    ///   a node must satisfy to be considered as a valid result. Defaults
    ///   to `0.5`.
    ///
    /// The internal index and node lookup maps are initialized empty.
    pub fn new(
        embedding_adapter: Option<Box<dyn EmbeddingAdapter>>,
        top_k: Option<usize>,
        min_similarity: Option<f32>,
    ) -> Self {
        let default_top_k = 10usize;
        let default_min_similarity = 0.5f32;

        SemanticSearch {
            embedding_adapter,
            top_k: top_k.unwrap_or(default_top_k),
            min_similarity: min_similarity.unwrap_or(default_min_similarity),
            _index: HashMap::new(),
            _node_lookup: HashMap::new(),
        }
    }

    /// Index nodes for search.
    ///
    /// Populates the in\-memory index with embeddings for the provided
    /// nodes. For each node:
    ///
    /// * If the node already has an embedding, it is inserted directly
    ///   into the index and lookup maps.
    /// * If the node is missing an embedding but an `embedding_adapter`
    ///   is available, an embedding is generated from the node's
    ///   description (or name as fallback) and then indexed.
    ///
    /// Nodes that fail embedding generation or do not produce a valid
    /// embedding are silently skipped.
    ///
    /// # Arguments
    ///
    /// * `nodes` \- List of `MemoryNode` instances to index.
    pub fn index_nodes(&mut self, nodes: Vec<MemoryNode>) {
        for node in nodes.into_iter() {
            if let Some(embedding) = node.embedding.clone() {
                self._index.insert(node.id.clone(), embedding);
                self._node_lookup.insert(node.id.clone(), node);
            } else if let Some(adapter) = &self.embedding_adapter {
                let text = if let Some(desc) = &node.description {
                    if !desc.is_empty() {
                        desc.clone()
                    } else {
                        node.name.clone()
                    }
                } else {
                    node.name.clone()
                };

                let mut node_cloned = node;
                // direct call instead of `catch_unwind`
                if let Some(embedding) = adapter.embed_text(&text) {
                    self._index
                        .insert(node_cloned.id.clone(), embedding.clone());
                    node_cloned.embedding = Some(embedding);
                    self._node_lookup
                        .insert(node_cloned.id.clone(), node_cloned);
                }
            }
        }
    }

    /// Search for similar nodes based on a query embedding.
    ///
    /// This method performs pure vector similarity search combined with
    /// hybrid ranking logic:
    ///
    /// * Computes cosine similarity between the query vector and all
    ///   indexed node embeddings.
    /// * Applies alias, canonical name, and node name boosts when the
    ///   original text query is provided.
    /// * Filters out nodes below the `min_similarity` threshold
    ///   (after boosts) and nodes that do not match the provided
    ///   metadata filters.
    /// * Applies importance weighting, recency boosts, and access
    ///   count boosts to derive a combined ranking score.
    ///
    /// Results are sorted by combined score in descending order and
    /// limited to `top_k` items.
    ///
    /// # Arguments
    ///
    /// * `query_embedding` \- Query embedding vector.
    /// * `top_k` \- Optional number of results to return; falls back to
    ///   the instance `top_k` default when `None`.
    /// * `min_similarity` \- Optional minimum effective similarity
    ///   threshold; falls back to the instance `min_similarity` default
    ///   when `None`.
    /// * `filters` \- Optional metadata filters; only nodes matching
    ///   these filters are included.
    /// * `query_text` \- Optional original text query, used for alias,
    ///   canonical name, and node name matching and boosting.
    ///
    /// # Returns
    ///
    /// A vector of `(MemoryNode, score)` tuples, ordered by descending
    /// combined score.
    pub fn search(
        &self,
        query_embedding: Vec<f32>,
        top_k: Option<usize>,
        min_similarity: Option<f32>,
        filters: Option<HashMap<String, String>>,
        query_text: Option<String>,
    ) -> Vec<(MemoryNode, f32)> {
        let effective_top_k = top_k.unwrap_or(self.top_k);
        let effective_min_similarity = min_similarity.unwrap_or(self.min_similarity);

        if self._index.is_empty() {
            return Vec::new();
        }

        let query_vector = query_embedding;

        let mut query_lower = String::new();
        let mut query_words: HashSet<String> = HashSet::new();
        if let Some(qt) = &query_text {
            query_lower = qt.to_lowercase();
            for word in query_lower.split_whitespace() {
                query_words.insert(word.to_string());
            }
        }

        let mut results: Vec<(MemoryNode, f32)> = Vec::new();

        for (node_id, node_vector) in self._index.iter() {
            let similarity = self._cosine_similarity(&query_vector, node_vector);

            let mut alias_boost: f32 = 0.0;
            let node_opt = self._node_lookup.get(node_id);

            if let Some(node) = node_opt {
                if query_text.is_some() {
                    if node.importance == MemoryImportance::EPHEMERAL {
                        continue;
                    }

                    if node.state == MemoryState::DELETED || node.state == MemoryState::ARCHIVED {
                        continue;
                    }

                    for alias in node.aliases.iter() {
                        let alias_lower = alias.to_lowercase();
                        if !query_lower.is_empty() && query_lower.contains(&alias_lower) {
                            alias_boost = alias_boost.max(0.3);
                            break;
                        }
                        let alias_words: HashSet<String> = alias_lower
                            .split_whitespace()
                            .map(|s| s.to_string())
                            .collect();

                        // Check if there is at least one common word between alias and query
                        let has_intersection = alias_words.iter().any(|w| query_words.contains(w));

                        if has_intersection {
                            alias_boost = alias_boost.max(0.15);
                        }
                    }

                    if let Some(canonical_name) = &node.canonical_name {
                        let cn_lower = canonical_name.to_lowercase();
                        if !query_lower.is_empty() && query_lower.contains(&cn_lower) {
                            alias_boost = alias_boost.max(0.25);
                        }
                    }

                    let name_lower = node.name.to_lowercase();
                    if !query_lower.is_empty() && query_lower.contains(&name_lower) {
                        alias_boost = alias_boost.max(0.25);
                    }
                }

                let mut effective_similarity = similarity + alias_boost;
                if effective_similarity > 1.0 {
                    effective_similarity = 1.0;
                }

                if effective_similarity >= effective_min_similarity {
                    if let Some(ref f) = filters {
                        if !self._matches_filters(node, f) {
                            continue;
                        }
                    }

                    let importance_weight = node.importance.value() as f32 / 10.0;

                    let mut recency_boost: f32 = 0.0;
                    let accessed_at = node.accessed_at;
                    let now: DateTime<Utc> = Utc::now();
                    let duration = now.signed_duration_since(accessed_at);
                    let hours_since = duration.num_seconds() as f32 / 3600.0;
                    if hours_since < 24.0 {
                        recency_boost = 0.1 * (1.0 - hours_since / 24.0);
                    }

                    let access_boost = (node.access_count as f32 * 0.01).min(0.1);

                    let combined_score = 0.50 * similarity
                        + 0.25 * importance_weight
                        + 0.15 * (alias_boost * 3.33)
                        + recency_boost
                        + access_boost;

                    results.push((node.clone(), combined_score));
                }
            }
        }

        results.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        results.truncate(effective_top_k);
        results
    }

    /// Search using a text query.
    ///
    /// This method requires that an `embedding_adapter` is available.
    /// It performs the following steps:
    ///
    /// * Generates an embedding for the provided text query using the
    ///   adapter.
    /// * If embedding generation fails or produces no embedding, an empty
    ///   result set is returned.
    /// * Delegates to the vector\-based `search` method, passing the
    ///   generated embedding and the original query text to enable
    ///   alias and name\-based hybrid scoring.
    ///
    /// # Arguments
    ///
    /// * `query` \- Text query used to generate the embedding.
    /// * `top_k` \- Optional number of results; falls back to the
    ///   instance default when `None`.
    /// * `min_similarity` \- Optional minimum effective similarity
    ///   threshold; falls back to the instance default when `None`.
    /// * `filters` \- Optional metadata filters to restrict results.
    ///
    /// # Returns
    ///
    /// A vector of `(MemoryNode, score)` tuples ordered by descending
    /// combined score.
    ///
    /// # Panics
    ///
    /// Panics if no `embedding_adapter` is configured.
    pub fn search_with_query(
        &self,
        query: String,
        top_k: Option<usize>,
        min_similarity: Option<f32>,
        filters: Option<HashMap<String, String>>,
    ) -> Vec<(MemoryNode, f32)> {
        let adapter = self
            .embedding_adapter
            .as_ref()
            .expect("Embedding adapter required for text queries");

        let embedding_opt = adapter.embed_text(&query);
        if embedding_opt.is_none() {
            return Vec::new();
        }
        let embedding = embedding_opt.unwrap();

        self.search(embedding, top_k, min_similarity, filters, Some(query))
    }

    /// Find entity names similar to a query.
    ///
    /// This method compares a query string to a list of entity names
    /// using embedding\-based cosine similarity:
    ///
    /// * Generates an embedding for the query using the embedding
    ///   adapter.
    /// * Generates embeddings for the provided entity names as a batch.
    /// * Computes cosine similarity between the query embedding and each
    ///   entity embedding.
    /// * Sorts entities by similarity in descending order and returns
    ///   the top `top_k` names.
    ///
    /// If the list of entity names is empty, no `embedding_adapter` is
    /// configured, or embedding generation fails, an empty list is
    /// returned.
    ///
    /// # Arguments
    ///
    /// * `query` \- Query text to compare against entity names.
    /// * `entity_names` \- List of entity names to search.
    /// * `top_k` \- Number of results to return, defaulting to `5`.
    ///
    /// # Returns
    ///
    /// A list of entity names ordered by descending semantic similarity
    /// to the query.
    pub fn find_similar_entities(
        &self,
        query: String,
        entity_names: Vec<String>,
        top_k: Option<usize>,
    ) -> Vec<String> {
        let effective_top_k = top_k.unwrap_or(5usize);

        if entity_names.is_empty() || self.embedding_adapter.is_none() {
            return Vec::new();
        }

        let adapter = match &self.embedding_adapter {
            Some(a) => a,
            None => return Vec::new(),
        };

        // direct calls instead of `catch_unwind`
        let query_embedding_opt = adapter.embed_text(&query);
        let entity_embeddings = adapter.embed_batch(&entity_names);

        let query_embedding = match query_embedding_opt {
            Some(e) => e,
            None => return Vec::new(),
        };

        // `embed_batch` already returns `Vec<Vec<f32>>`, no `Option`
        if entity_embeddings.is_empty() {
            return Vec::new();
        }

        let query_vector = query_embedding;

        let mut scored: Vec<(String, f32)> = Vec::new();
        for (i, name) in entity_names.iter().enumerate() {
            if i >= entity_embeddings.len() {
                break;
            }
            let entity_vector = &entity_embeddings[i];
            let similarity = self._cosine_similarity(&query_vector, entity_vector);
            scored.push((name.clone(), similarity));
        }

        scored.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        scored
            .into_iter()
            .take(effective_top_k)
            .map(|(name, _)| name)
            .collect()
    }

    /// Calculate cosine similarity between two vectors.
    ///
    /// Computes:
    ///
    /// `dot(a, b) \/ (norm(a) \* norm(b))`
    ///
    /// If either vector has zero magnitude, the similarity is defined
    /// as `0.0`.
    ///
    /// # Arguments
    ///
    /// * `a` \- First vector.
    /// * `b` \- Second vector.
    ///
    /// # Returns
    ///
    /// Cosine similarity value in the range \[0\.0, 1\.0\] when both
    /// vectors are non\-zero, or `0.0` when at least one vector has
    /// zero norm.
    fn _cosine_similarity(&self, a: &Vec<f32>, b: &Vec<f32>) -> f32 {
        let mut norm_a: f32 = 0.0;
        let mut norm_b: f32 = 0.0;
        let mut dot: f32 = 0.0;

        let len = a.len().min(b.len());
        for i in 0..len {
            let va = a[i];
            let vb = b[i];
            dot += va * vb;
            norm_a += va * va;
            norm_b += vb * vb;
        }

        if norm_a == 0.0 || norm_b == 0.0 {
            return 0.0;
        }

        dot / (norm_a.sqrt() * norm_b.sqrt())
    }

    /// Check if a node matches the provided filters.
    ///
    /// Supported filters:
    ///
    /// * `"entity_type"` \- Case\-insensitive comparison against
    ///   `node.entity_type`.
    /// * `"min_importance"` \- Numeric threshold compared against
    ///   `node.importance.value()`. Nodes with lower importance are
    ///   excluded.
    /// * `"state"` \- Exact match against the `node.state` variant name.
    /// * Any other key present in `node.properties` is compared for
    ///   exact value equality.
    ///
    /// Filters that do not match any known field or property key are
    /// ignored.
    ///
    /// # Arguments
    ///
    /// * `node` \- Node to check.
    /// * `filters` \- Map of filter keys and values.
    ///
    /// # Returns
    ///
    /// `true` if the node satisfies all filters, `false` otherwise.
    fn _matches_filters(&self, node: &MemoryNode, filters: &HashMap<String, String>) -> bool {
        for (key, value) in filters.iter() {
            let key = key.as_str();
            if key == "entity_type" {
                if node.entity_type.to_lowercase() != value.to_lowercase() {
                    return false;
                }
            } else if key == "min_importance" {
                if let Ok(min_importance_value) = value.parse::<i32>() {
                    if node.importance.value() < min_importance_value as u8 {
                        return false;
                    }
                }
            } else if key == "state" {
                if format!("{:?}", node.state) != *value {
                    return false;
                }
            } else if let Some(prop_val) = node.properties.get(key) {
                if prop_val != value {
                    return false;
                }
            }
        }
        true
    }

    /// Clear the search index.
    ///
    /// Empties both the internal embedding index and the node lookup
    /// map. After this call, no nodes will be returned by search
    /// operations until new nodes are indexed.
    pub fn clear_index(&mut self) {
        self._index.clear();
        self._node_lookup.clear();
    }
}
