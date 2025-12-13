//! Graph algorithms for the in-memory knowledge graph.
//!
//! This module mirrors the Python `graphmem_core.graph` package and
//! provides pure graph algorithms over the `Memory` container:
//!
//! * `GraphTraversal` - BFS / DFS / multi-hop traversal
//! * `EntityResolver` - string- and embedding-based entity resolution
//! * `CommunityDetector` - community detection and cluster summarization

pub mod community;
pub mod entity_resolver;
pub mod traversal;
