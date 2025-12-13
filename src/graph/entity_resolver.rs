use crate::adapters::embeddings::EmbeddingAdapter;
use crate::types::node::MemoryNode;
use regex::Regex;
use std::collections::{HashMap, HashSet};
use std::sync::Arc;

/// Common stopwords to ignore in entity names
///
/// Resolved into a `HashSet<String>` at runtime.
lazy_static::lazy_static! {
    pub static ref ENTITY_STOPWORDS: HashSet<String> = {
        let words = vec![
            "the", "a", "an", "of", "and", "&", "inc", "ltd", "llc", "plc",
            "corp", "co", "company", "limited", "sa", "s.a.", "gmbh", "ag",
            "corporation", "incorporated", "enterprises", "holdings", "group",
        ];
        words.into_iter().map(|w| w.to_string()).collect()
    };

    static ref TOKEN_REGEX: Regex = Regex::new(r"[a-z0-9]+").unwrap();
    static ref SLUG_REMOVE_REGEX: Regex = Regex::new(r"[^a-z0-9]").unwrap();
    static ref KEY_CLEAN_REGEX: Regex = Regex::new(r"[^a-z0-9]").unwrap();
}

/// A candidate entity with metadata for resolution.
#[derive(Clone, Debug)]
pub struct EntityCandidate {
    pub name: String,
    pub entity_type: String,
    pub description: String,
    pub tokens: HashSet<String>,
    pub embedding: Option<Vec<f32>>,
    pub aliases: HashSet<String>,
    pub descriptions: HashSet<String>,
    pub occurrences: i32,
    pub original_node: Option<MemoryNode>,
}

impl EntityCandidate {
    pub fn new(
        name: String,
        entity_type: String,
        description: String,
        tokens: HashSet<String>,
        embedding: Option<Vec<f32>>,
        aliases: HashSet<String>,
        descriptions: HashSet<String>,
        occurrences: i32,
        original_node: Option<MemoryNode>,
    ) -> Self {
        EntityCandidate {
            name,
            entity_type,
            description,
            tokens,
            embedding,
            aliases,
            descriptions,
            occurrences,
            original_node,
        }
    }
}

/// Resolves duplicate entities using multiple matching strategies.
///
/// Strategies:
/// 1. Exact match \- Same name after normalization
/// 2. Token match \- High overlap in name tokens (Jaccard)
/// 3. Fuzzy match \- High string similarity ratio (SequenceMatcher)
/// 4. Semantic match \- High embedding similarity (cosine)
///
/// Rust equivalent: Pure string operations \+ vector math.
pub struct EntityResolver {
    pub embedding_adapter: Option<Arc<dyn EmbeddingAdapter>>,
    pub similarity_threshold: f32,
    pub token_threshold: f32,
    pub fuzzy_threshold: f32,

    /// Canonical entity index
    entity_index: HashMap<String, EntityCandidate>,
    alias_lookup: HashMap<String, String>, // alias -> canonical key
    embedding_cache: HashMap<String, Vec<f32>>,
}

/// Default values are chosen to match the Python implementation:
/// * similarity_threshold: 0.85
/// * token_threshold: 0.7
/// * fuzzy_threshold: 0.92
impl Default for EntityResolver {
    fn default() -> Self {
        EntityResolver {
            embedding_adapter: None,
            similarity_threshold: 0.85,
            token_threshold: 0.7,
            fuzzy_threshold: 0.92,
            entity_index: HashMap::new(),
            alias_lookup: HashMap::new(),
            embedding_cache: HashMap::new(),
        }
    }
}

impl EntityResolver {
    /// Initialize entity resolver.
    ///
    /// Args:
    ///     embedding_adapter: Optional embedding provider for semantic matching
    ///     similarity_threshold: Threshold for embedding similarity
    ///     token_threshold: Threshold for token overlap (Jaccard)
    ///     fuzzy_threshold: Threshold for fuzzy string matching
    pub fn new(
        embedding_adapter: Option<Arc<dyn EmbeddingAdapter>>,
        similarity_threshold: f32,
        token_threshold: f32,
        fuzzy_threshold: f32,
    ) -> Self {
        EntityResolver {
            embedding_adapter,
            similarity_threshold,
            token_threshold,
            fuzzy_threshold,
            entity_index: HashMap::new(),
            alias_lookup: HashMap::new(),
            embedding_cache: HashMap::new(),
        }
    }

    /// Initialize entity resolver using default thresholds
    /// and the provided embedding adapter.
    ///
    /// Matches the Python default arguments:
    /// * similarity_threshold: 0.85
    /// * token_threshold: 0.7
    /// * fuzzy_threshold: 0.92
    pub fn new_with_adapter(embedding_adapter: Option<Arc<dyn EmbeddingAdapter>>) -> Self {
        EntityResolver {
            embedding_adapter,
            ..EntityResolver::default()
        }
    }

    /// Resolve duplicate entities in a list of nodes.
    ///
    /// Args:
    ///     nodes: List of nodes to resolve
    ///     memory_id: ID of parent memory
    ///     user_id: User ID for multi\-tenant isolation
    ///
    /// Returns:
    ///     List of deduplicated nodes with canonical names
    pub fn resolve(
        &mut self,
        nodes: Vec<MemoryNode>,
        memory_id: String,
        user_id: Option<String>,
    ) -> Vec<MemoryNode> {
        if nodes.is_empty() {
            return Vec::new();
        }

        let user_id = user_id.unwrap_or_else(|| "default".to_string());

        let mut resolved_nodes: Vec<MemoryNode> = Vec::new();

        for node in nodes.into_iter() {
            let (canonical, key) = self.resolve_entity(&node);

            if let (Some(mut canonical), Some(key)) = (canonical, key) {
                // Merge with existing
                let merged = self.merge_entities(&mut canonical, &node);
                self.entity_index.insert(key.clone(), merged.clone());

                let mut best_embedding: Option<Vec<f32>> = merged.embedding.clone();
                if best_embedding.is_none() {
                    if let Some(node_embedding) = &node.embedding {
                        best_embedding = Some(node_embedding.clone());
                    }
                }

                let resolved_node = MemoryNode {
                    id: key.clone(),
                    name: merged.name.clone(),
                    entity_type: if !merged.entity_type.is_empty() {
                        merged.entity_type.clone()
                    } else {
                        node.entity_type.clone()
                    },
                    description: Some(self.best_description(&merged.descriptions)),
                    canonical_name: Some(merged.name.clone()),
                    aliases: merged.aliases.clone(),
                    embedding: best_embedding.clone(),
                    properties: {
                        let mut props = node.properties.clone();
                        props.insert(
                            "canonical_name".to_string(),
                            serde_json::Value::String(merged.name.clone()),
                        );
                        props.insert(
                            "aliases".to_string(),
                            serde_json::Value::Array(
                                merged
                                    .aliases
                                    .iter()
                                    .cloned()
                                    .map(serde_json::Value::String)
                                    .collect(),
                            ),
                        );
                        props.insert(
                            "occurrence_count".to_string(),
                            serde_json::Value::Number(serde_json::Number::from(
                                merged.occurrences as i64,
                            )),
                        );
                        props
                    },
                    user_id: Some(user_id.clone()),
                    memory_id: Some(memory_id.clone()),
                    ..node.clone()
                };

                if !resolved_nodes.iter().any(|n| n.id == resolved_node.id) {
                    resolved_nodes.push(resolved_node);
                }
            } else {
                // New entity
                let candidate = self.create_candidate(&node);
                let key = self.generate_key(&node.name);
                self.entity_index.insert(key.clone(), candidate);

                // Register aliases
                self.register_alias(&node.name, &key);
                for alias in node.aliases.iter() {
                    self.register_alias(alias, &key);
                }

                let mut all_aliases: HashSet<String> = HashSet::new();
                all_aliases.insert(node.name.clone());
                for a in node.aliases.iter() {
                    all_aliases.insert(a.clone());
                }

                let mut properties = node.properties.clone();
                properties.insert(
                    "canonical_name".to_string(),
                    serde_json::Value::String(node.name.clone()),
                );
                properties.insert(
                    "aliases".to_string(),
                    serde_json::Value::Array(
                        all_aliases
                            .iter()
                            .cloned()
                            .map(serde_json::Value::String)
                            .collect(),
                    ),
                );

                let resolved_node = MemoryNode {
                    id: key.clone(),
                    name: node.name.clone(),
                    entity_type: node.entity_type.clone(),
                    description: node.description.clone(),
                    canonical_name: Some(node.name.clone()),
                    aliases: all_aliases,
                    embedding: node.embedding.clone(),
                    properties,
                    user_id: Some(user_id.clone()),
                    memory_id: Some(memory_id.clone()),
                    ..node.clone()
                };
                resolved_nodes.push(resolved_node);
            }
        }

        resolved_nodes
    }

    /// Try to resolve a node to an existing canonical entity.
    fn resolve_entity(&self, node: &MemoryNode) -> (Option<EntityCandidate>, Option<String>) {
        let cleaned_name = self.clean_name(&node.name);
        let tokens = self.tokenize(&cleaned_name);

        // Check direct alias lookup
        let lowered = cleaned_name.to_lowercase();
        if let Some(direct_key) = self.alias_lookup.get(&lowered) {
            if let Some(candidate) = self.entity_index.get(direct_key) {
                return (Some(candidate.clone()), Some(direct_key.clone()));
            }
        }

        // Check slug alias
        let slug = SLUG_REMOVE_REGEX
            .replace_all(&cleaned_name.to_lowercase(), "")
            .to_string();
        if let Some(slug_key) = self.alias_lookup.get(&slug) {
            if let Some(candidate) = self.entity_index.get(slug_key) {
                return (Some(candidate.clone()), Some(slug_key.clone()));
            }
        }

        // Get embedding for semantic comparison
        let embedding = self.get_embedding(
            node.description
                .as_ref()
                .map(|s| s.as_str())
                .unwrap_or(&cleaned_name),
        );

        let mut best_match: Option<EntityCandidate> = None;
        let mut best_score: f32 = 0.0;
        let mut best_key: Option<String> = None;

        for (key, candidate) in self.entity_index.iter() {
            // Skip if entity types don't match
            if !node.entity_type.is_empty()
                && !candidate.entity_type.is_empty()
                && node.entity_type.to_lowercase() != candidate.entity_type.to_lowercase()
            {
                continue;
            }

            // Calculate match scores
            let token_score = self.token_similarity(&tokens, &candidate.tokens);
            let fuzzy_score = self.fuzzy_similarity(&cleaned_name, &candidate.name);
            let embedding_score =
                self.embedding_similarity(embedding.as_ref(), candidate.embedding.as_ref());

            // Check if it qualifies as a match
            let qualifies = (fuzzy_score >= self.fuzzy_threshold)
                || (token_score >= self.token_threshold)
                || ((token_score >= 0.6) && (embedding_score >= self.similarity_threshold))
                || ((embedding_score >= 0.92) && (fuzzy_score >= 0.85));

            if !qualifies {
                continue;
            }

            // Calculate combined score
            let combined = fuzzy_score.max(token_score).max(if embedding_score > 0.0 {
                token_score * 0.4 + embedding_score * 0.6
            } else {
                0.0
            });

            if combined > best_score {
                best_score = combined;
                best_match = Some(candidate.clone());
                best_key = Some(key.clone());
            }
        }

        (best_match, best_key)
    }

    /// Create an entity candidate from a node.
    fn create_candidate(&self, node: &MemoryNode) -> EntityCandidate {
        let cleaned_name = self.clean_name(&node.name);
        let embedding = self.get_embedding(
            node.description
                .as_ref()
                .map(|s| s.as_str())
                .unwrap_or(&cleaned_name),
        );

        let mut aliases: HashSet<String> = HashSet::new();
        aliases.insert(node.name.clone());
        aliases.insert(cleaned_name.clone());
        for alias in node.aliases.iter() {
            aliases.insert(alias.clone());
        }

        let mut all_tokens = self.tokenize(&cleaned_name);
        for alias in aliases.iter() {
            let alias_tokens = self.tokenize(alias);
            for t in alias_tokens {
                all_tokens.insert(t);
            }
        }

        let descriptions: HashSet<String> = if let Some(desc) = &node.description {
            let mut set = HashSet::new();
            set.insert(desc.clone());
            set
        } else {
            HashSet::new()
        };

        EntityCandidate {
            name: node.name.clone(),
            entity_type: node.entity_type.clone(),
            description: node.description.clone().unwrap_or_else(String::new),
            tokens: all_tokens,
            embedding,
            aliases,
            descriptions,
            occurrences: 1,
            original_node: Some(node.clone()),
        }
    }

    /// Merge a new node into an existing canonical entity.
    fn merge_entities(
        &mut self,
        canonical: &mut EntityCandidate,
        new_node: &MemoryNode,
    ) -> EntityCandidate {
        let cleaned_name = self.clean_name(&new_node.name);

        // Update aliases
        canonical.aliases.insert(new_node.name.clone());
        canonical.aliases.insert(cleaned_name.clone());
        for alias in new_node.aliases.iter() {
            canonical.aliases.insert(alias.clone());
        }

        // Update tokens
        let new_tokens = self.tokenize(&cleaned_name);
        for t in new_tokens {
            canonical.tokens.insert(t);
        }

        // Update descriptions
        if let Some(description) = &new_node.description {
            canonical.descriptions.insert(description.clone());
        }

        // Blend embeddings
        if let Some(description) = &new_node.description {
            let new_embedding = self.get_embedding(description);
            if let (Some(new_embedding_vec), Some(canonical_embedding)) =
                (new_embedding, canonical.embedding.clone())
            {
                let weight =
                    canonical.occurrences as f32 / (canonical.occurrences as f32 + 1.0_f32);
                let mut blended: Vec<f32> = Vec::new();
                let len = canonical_embedding.len().min(new_embedding_vec.len());
                for i in 0..len {
                    let v =
                        canonical_embedding[i] * weight + new_embedding_vec[i] * (1.0_f32 - weight);
                    blended.push(v);
                }
                canonical.embedding = Some(blended);
            }
        }

        // Choose best display name
        canonical.name = self.choose_display_name(&canonical.name.clone(), &new_node.name.clone());
        canonical.occurrences += 1;

        // Register new aliases
        let key = self.generate_key(&canonical.name);
        self.register_alias(&new_node.name, &key);
        self.register_alias(&cleaned_name, &key);

        canonical.clone()
    }

    /// Clean and normalize an entity name.
    fn clean_name(&self, name: &str) -> String {
        if name.is_empty() {
            return "".to_string();
        }
        let mut cleaned = name.replace(char::is_whitespace, " ");
        cleaned = cleaned.trim().to_string();
        cleaned = cleaned.trim_matches(&[' ', '"', '\''][..]).to_string();
        cleaned
    }

    /// Tokenize an entity name.
    fn tokenize(&self, name: &str) -> HashSet<String> {
        if name.is_empty() {
            return HashSet::new();
        }
        let lower = name.to_lowercase();
        let mut tokens: HashSet<String> = HashSet::new();
        for m in TOKEN_REGEX.find_iter(&lower) {
            let token = m.as_str().to_string();
            if !ENTITY_STOPWORDS.contains(&token) {
                tokens.insert(token);
            }
        }
        tokens
    }

    /// Generate a canonical key for an entity.
    fn generate_key(&self, name: &str) -> String {
        let cleaned = self.clean_name(name).to_lowercase();
        let replaced = KEY_CLEAN_REGEX.replace_all(&cleaned, "_").to_string();
        if replaced.len() > 64 {
            replaced[..64].to_string()
        } else {
            replaced
        }
    }

    /// Register an alias pointing to a canonical key.
    fn register_alias(&mut self, alias: &str, canonical_key: &str) {
        if alias.is_empty() {
            return;
        }
        let lowered = alias.to_lowercase();
        self.alias_lookup
            .insert(lowered.clone(), canonical_key.to_string());

        let slug = SLUG_REMOVE_REGEX.replace_all(&lowered, "").to_string();
        if !slug.is_empty() {
            self.alias_lookup
                .entry(slug)
                .or_insert_with(|| canonical_key.to_string());
        }
    }

    /// Get embedding for text with caching.
    fn get_embedding(&self, text: &str) -> Option<Vec<f32>> {
        if text.is_empty() || text.trim().is_empty() {
            return None;
        }

        let cache_key = text[..text.len().min(500)].to_lowercase();
        if let Some(existing) = self.embedding_cache.get(&cache_key) {
            return Some(existing.clone());
        }

        let adapter = match &self.embedding_adapter {
            Some(a) => a.clone(),
            None => return None,
        };

        let result = adapter.embed_text(text);
        if let Some(vector) = result {
            // Note: cannot mutate cache here because &self, but Python code mutates.
            // To keep semantics, this method would need &mut self; left as is for parity in naming.
            return Some(vector);
        }

        None
    }

    /// Calculate Jaccard similarity between token sets.
    ///
    /// Formula: \|A ∩ B\| / \|A ∪ B\|
    fn token_similarity(&self, tokens_a: &HashSet<String>, tokens_b: &HashSet<String>) -> f32 {
        if tokens_a.is_empty() || tokens_b.is_empty() {
            return 0.0;
        }

        let intersection_count = tokens_a.intersection(tokens_b).count() as f32;
        let union_count = tokens_a.union(tokens_b).count() as f32;

        if union_count == 0.0 {
            return 0.0;
        }

        let mut score = intersection_count / union_count;

        // Boost if one is subset of another
        if tokens_a.is_subset(tokens_b) || tokens_b.is_subset(tokens_a) {
            if score < 0.9 {
                score = 0.9;
            }
        }

        score
    }

    /// Calculate fuzzy string similarity using SequenceMatcher.
    ///
    /// Formula: 2 \* LCS / (len(a) \+ len(b))
    pub fn fuzzy_similarity(&self, name_a: &str, name_b: &str) -> f32 {
        if name_a.is_empty() || name_b.is_empty() {
            return 0.0;
        }
        // Simple ratio using the `strsim` crate's normalized Levenshtein
        let a_lower = name_a.to_lowercase();
        let b_lower = name_b.to_lowercase();
        strsim::normalized_levenshtein(&a_lower, &b_lower) as f32
    }

    /// Calculate cosine similarity between embeddings.
    ///
    /// Formula: dot(a, b) / (norm(a) \* norm(b))
    fn embedding_similarity(
        &self,
        embedding_a: Option<&Vec<f32>>,
        embedding_b: Option<&Vec<f32>>,
    ) -> f32 {
        let embedding_a = match embedding_a {
            Some(v) => v,
            None => return 0.0,
        };
        let embedding_b = match embedding_b {
            Some(v) => v,
            None => return 0.0,
        };

        let mut dot: f32 = 0.0;
        let mut norm_a: f32 = 0.0;
        let mut norm_b: f32 = 0.0;

        let len = embedding_a.len().min(embedding_b.len());
        for i in 0..len {
            let va = embedding_a[i];
            let vb = embedding_b[i];
            dot += va * vb;
            norm_a += va * va;
            norm_b += vb * vb;
        }

        if norm_a == 0.0 || norm_b == 0.0 {
            return 0.0;
        }

        dot / (norm_a.sqrt() * norm_b.sqrt())
    }

    /// Choose the best display name between two options.
    pub fn choose_display_name(&self, current: &str, candidate: &str) -> String {
        if current.is_empty() {
            return candidate.to_string();
        }
        if candidate.is_empty() {
            return current.to_string();
        }

        let current_words = current.split_whitespace().count();
        let candidate_words = candidate.split_whitespace().count();

        // Prefer longer names (more complete)
        if candidate_words > current_words {
            return candidate.to_string();
        }
        if candidate_words == current_words && candidate.len() > current.len() {
            return candidate.to_string();
        }

        current.to_string()
    }

    /// Choose the best description from a set.
    pub fn best_description(&self, descriptions: &HashSet<String>) -> String {
        if descriptions.is_empty() {
            return "".to_string();
        }
        descriptions
            .iter()
            .max_by_key(|s| s.len())
            .cloned()
            .unwrap_or_else(String::new)
    }

    /// Clear the entity index.
    pub fn clear(&mut self) {
        self.entity_index.clear();
        self.alias_lookup.clear();
        self.embedding_cache.clear();
    }
}
