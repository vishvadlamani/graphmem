# GraphMem (Rust)

In\-memory graph\-based memory store with semantic retrieval, entity resolution, and traversal utilities.  
This is a Rust port of the `graphmem_core` types and retrieval logic.

## Features

- **Core types** (`src/types`)
    - `MemoryNode`, `MemoryEdge`, `MemoryCluster`, `MemoryImportance`, `MemoryState`, events, queries
- **Semantic search** (`src/retrieval/semantic_search.rs`)
    - Embedding\-based similarity using an `EmbeddingAdapter` trait
    - Alias and canonical name boosts
    - Importance / recency / access\-count ranking
    - Simple metadata filtering
- **Ranking** (`src/retrieval/ranking.rs`)
    - Weighted combination of:
        - semantic similarity
        - importance
        - recency (exponential decay)
        - access frequency (log saturation)
    - Reciprocal Rank Fusion (RRF)
    - Maximal Marginal Relevance (MMR) diversification
- **Graph traversal** (`src/graph/traversal.rs`)
    - BFS / DFS
    - Multi\-hop neighborhood extraction
    - Shortest path via BFS
    - Connected component and subgraph extraction
- **Entity resolution** (`src/graph/entity_resolver.rs`)
    - Deduplicates entities across `MemoryNode`s
    - Token, fuzzy, and semantic matching
    - Canonical name and alias management

## Project layout

- `src/types/mod.rs` – Core type modules
    - `src/types/memory.rs` – Memory container and high\-level operations
    - `src/types/node.rs` – Node model
    - `src/types/edge.rs` – Edge model
    - `src/types/cluster.rs` – Memory clusters
    - `src/types/enums.rs` – Enums like `MemoryImportance`, `MemoryState`
- `src/retrieval/semantic_search.rs` – In\-memory semantic search index
- `src/retrieval/ranking.rs` – Ranking and diversification
- `src/graph/traversal.rs` – BFS/DFS and graph utilities
- `src/graph/entity_resolver.rs` – Entity deduplication and canonicalization
- `src/adapters/embeddings.rs` – `EmbeddingAdapter` trait (implement for your provider)

## Getting started

### Requirements

- Rust toolchain (stable)
- Linux (project is developed and tested on Linux, other OSes may work)

### Build

```bash
cargo build
```

### Run tests
```bash
cargo test
```

### Generate rust docs

```bash
cargo doc --open
```

## Usage overview

#### 1. Providing embeddings
Implement EmbeddingAdapter in src/adapters/embeddings.rs to connect your embedding backend:
```rust
pub struct MyEmbeddingAdapter;

impl EmbeddingAdapter for MyEmbeddingAdapter {
fn embed_text(&self, text: &str) -> Option<Vec<f32>> {
// Call your embedding service here
Some(vec![0.0; 768])
}

    fn embed_batch(&self, texts: &[String]) -> Vec<Vec<f32>> {
        texts.iter().map(|_| vec![0.0; 768]).collect()
    }
}
```

#### 2. Indexing and semantic search


```rust
use crate::retrieval::semantic_search::SemanticSearch;
use crate::types::node::MemoryNode;
use crate::adapters::embeddings::EmbeddingAdapter;

let adapter: Box<dyn EmbeddingAdapter> = Box::new(MyEmbeddingAdapter);

let mut search = SemanticSearch::new(Some(adapter), Some(10), Some(0.5));

let nodes: Vec<MemoryNode> = vec![/* your nodes here */];
search.index_nodes(nodes);

let results = search.search_with_query(
    "example query".to_string(),
    Some(10),
    Some(0.5),
    None,
);
```

#### 3. Ranking utilities

```rust
use crate::retrieval::ranking::Ranking;

let ranking = Ranking::default();
let scored = ranking.rank_nodes(nodes_with_similarity, None);
```

#### 4. Graph traversal

```rust
use crate::graph::traversal::GraphTraversal;
use crate::types::memory::Memory;

let traversal = GraphTraversal::default();
let start_ids = vec!["node\_1".to_string()];
let distances = traversal.bfs(&start_ids, &memory, None, None);
```

#### 5. Entity resolution

```rust
use crate::graph::entity_resolver::EntityResolver;
use std::sync::Arc;

let adapter = Arc::new(MyEmbeddingAdapter);
let mut resolver = EntityResolver::new_with_adapter(Some(adapter));

let deduped_nodes = resolver.resolve(nodes, "memory\_id".to_string(), Some("user\_id".to_string()));
```

## License
This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.