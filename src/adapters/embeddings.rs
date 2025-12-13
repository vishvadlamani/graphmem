/// Adapter trait for embedding providers.
///
/// Implementations of this trait provide access to text embedding models,
/// such as remote HTTP services or local models. The concrete transport
/// or backend is not specified here; this is only the abstraction.
///
/// The trait is intended to be usable in concurrent contexts, so
/// implementors are typically `Send` and `Sync`.
pub trait EmbeddingAdapter: Send + Sync {
    /// Generate an embedding for a single text.
    ///
    /// # Parameters
    ///
    /// * `text` \- input text to embed.
    ///
    /// # Returns
    ///
    /// * `Some(Vec<f32>)` \- embedding vector (for example, 1536\-dimensional),
    ///   when the embedding was successfully generated.
    /// * `None` \- when the embedding could not be generated (for example,
    ///   due to an internal error in the adapter or the underlying service).
    fn embed_text(&self, text: &str) -> Option<Vec<f32>>;

    /// Generate embeddings for multiple texts.
    ///
    /// # Parameters
    ///
    /// * `texts` \- slice of input texts to embed.
    ///
    /// # Returns
    ///
    /// A `Vec<Vec<f32>>` containing one embedding vector for each input text,
    /// in the same order as the input slice.
    ///
    /// Implementations should ensure that the length of the returned vector
    /// is equal to the length of `texts`. Any error handling or fallback
    /// strategy is implementation\-defined.
    fn embed_batch(&self, texts: &[String]) -> Vec<Vec<f32>>;
}
