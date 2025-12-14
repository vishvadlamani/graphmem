/// Cache Adapter Protocol.
///
/// Rust equivalent:
///     pub trait CacheAdapter: Send + Sync {
///         fn get(&self, key: &str) -> Option<Vec<u8>>;
///         fn set(&self, key: &str, value: &[u8], ttl_secs: u64) -> Result<()>;
///         fn delete(&self, key: &str) -> Result<()>;
///         fn invalidate_pattern(&self, pattern: &str) -> Result<()>;
///     }
use std::collections::HashMap;

use anyhow::Result;
use serde_json::Value;

/// Protocol for caching backends.
///
/// Implementations handle caching with:
/// - Redis
/// - In-memory (development)
/// - Any other cache
///
/// This is NOT part of core - it's the interface that infrastructure implements.
pub trait CacheAdapter: Send + Sync {
    /// Get value from cache.
    ///
    /// Args:
    ///     key: Cache key
    ///
    /// Returns:
    ///     Cached value or None
    fn get(&self, key: &str) -> Option<Value>;

    /// Set value in cache.
    ///
    /// Args:
    ///     key: Cache key
    ///     value: Value to cache
    ///     ttl: Time-to-live in seconds
    ///
    /// Returns:
    ///     True if successful
    fn set(&self, key: &str, value: &Value, ttl: u64) -> Result<bool>;

    /// Delete value from cache.
    ///
    /// Args:
    ///     key: Cache key
    fn delete(&self, key: &str) -> Result<()>;

    /// Invalidate all cache entries for a memory.
    ///
    /// Args:
    ///     memory_id: Memory ID
    ///     user_id: User ID for multi-tenant isolation
    fn invalidate(&self, memory_id: &str, user_id: &str);

    // Specialized methods matching the full implementation

    /// Get cached embedding.
    fn get_embedding(&self, text_hash: &str) -> Option<Vec<f32>>;

    /// Cache an embedding.
    fn cache_embedding(
        &self,
        text_hash: &str,
        embedding: &[f32],
        ttl: u64,
    ) -> Result<bool>;

    /// Get cached search results.
    fn get_search_result(
        &self,
        memory_id: &str,
        query_hash: &str,
        user_id: &str,
    ) -> Option<Vec<HashMap<String, Value>>>;

    /// Cache search results.
    fn cache_search_result(
        &self,
        memory_id: &str,
        query_hash: &str,
        results: &[HashMap<String, Value>],
        user_id: &str,
        ttl: u64,
    ) -> Result<bool>;
}