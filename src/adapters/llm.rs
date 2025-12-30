//! LLM Adapter Protocol.
//!
//! Rust equivalent of `graphmem_core.adapters.llm.LLMAdapter`.
//!
//! Implementations handle HTTP calls to:
//! - OpenAI
//! - Azure OpenAI
//! - Anthropic
//! - Ollama
//! - Any OpenAI-compatible API
//!
//! This is NOT part of core - it's the interface that infrastructure implements.

use std::error::Error;
use std::pin::Pin;

/// Result type used by LLM adapter operations.
pub type Result<T> = std::result::Result<T, Box<dyn Error + Send + Sync>>;

/// Adapter trait for LLM providers.
///
/// Direct parity with Python `LLMAdapter`:
/// - `complete(prompt, temperature=0.1, max_tokens=4000) -> str`
/// - `chat(messages, temperature=0.1, max_tokens=4000) -> str`
///
/// In Rust, `messages` is a `Vec<std::collections::HashMap<String, String>>`
/// to match `List[Dict[str, str]]` without introducing new types.
pub trait LLMAdapter: Send + Sync {
    /// Generate completion for a prompt.
    ///
    /// * `prompt` \- Prompt to complete
    /// * `temperature` \- Sampling temperature (0\.0 = deterministic)
    /// * `max_tokens` \- Maximum tokens in response
    ///
    /// Returns generated text completion.
    fn complete<'a>(
        &'a mut self,
        prompt: &'a str,
        temperature: f64,
        max_tokens: usize,
    ) -> Pin<Box<dyn Future<Output = Result<String>> + Send + 'a>>;

    /// Generate chat completion.
    ///
    /// * `messages` \- List of `{ "role": "...", "content": "..." }` maps
    /// * `temperature` \- Sampling temperature
    /// * `max_tokens` \- Maximum tokens in response
    ///
    /// Returns generated response text.
    fn chat<'a>(
        &'a mut self,
        messages: Vec<std::collections::HashMap<String, String>>,
        temperature: f64,
        max_tokens: usize,
    ) -> Pin<Box<dyn Future<Output = Result<String>> + Send + 'a>>;
}
