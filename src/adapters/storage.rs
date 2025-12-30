//! Storage Adapter Protocol.
//!
//! Rust equivalent:
//!     pub trait StorageAdapter: Send + Sync {
//!         fn save_memory(&self, memory: &Memory) -> Result<()>;
//!         fn load_memory(&self, memory_id: &str, user_id: Option<&str>) -> Result<Option<Memory>>;
//!         fn delete_memory(&self, memory_id: &str) -> Result<()>;
//!         fn list_memories(&self) -> Result<Vec<String>>;
//!     }

use std::error::Error;

/// Protocol for storage backends.
///
/// Implementations handle persistence to:
/// \- Neo4j (graph database)
/// \- Turso/SQLite (embedded)
/// \- In-memory (development)
/// \- Any other storage
///
/// This is NOT part of core - it's the interface that infrastructure implements.
pub trait StorageAdapter<M>: Send + Sync {
    /// Save memory to persistent storage.
    ///
    /// Args:
    ///     memory: Memory object to save
    fn save_memory(&mut self, memory: &M) -> Result<(), Box<dyn Error + Send + Sync>>;

    /// Load memory from storage.
    ///
    /// Args:
    ///     memory_id: ID of memory to load
    ///     user_id: Optional user ID for multi\-tenant filtering
    ///
    /// Returns:
    ///     Memory object or None if not found
    fn load_memory(
        &mut self,
        memory_id: &str,
        user_id: Option<&str>,
    ) -> Result<Option<M>, Box<dyn Error + Send + Sync>>;

    /// Delete memory from storage.
    ///
    /// Args:
    ///     memory_id: ID of memory to delete
    fn delete_memory(&mut self, memory_id: &str) -> Result<(), Box<dyn Error + Send + Sync>>;

    /// List all memory IDs in storage.
    ///
    /// Returns:
    ///     List of memory IDs
    fn list_memories(&mut self) -> Result<Vec<String>, Box<dyn Error + Send + Sync>>;

    /// Close connection to storage.
    fn close(&mut self) -> Result<(), Box<dyn Error + Send + Sync>>;
}
