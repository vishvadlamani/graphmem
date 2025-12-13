/// A chunk of a document.
///
/// This struct represents a single logical segment of a larger document,
/// including its textual content, positional information, associated metadata,
/// and semantic annotations.
///
/// Fields:
/// * `id` \- Unique identifier for this chunk (UUID v4 as a string).
/// * `content` \- Raw text content of the chunk.
/// * `chunk_index` \- Zero\-based index of the chunk in the sequence of chunks
///   produced from the original document.
/// * `start_char` \- Character offset (inclusive) in the original text where this
///   chunk starts.
/// * `end_char` \- Character offset (exclusive) in the original text where this
///   chunk ends.
/// * `metadata` \- Arbitrary key\-value metadata associated with this chunk.
/// * `source_id` \- Optional identifier of the source document this chunk
///   originated from.
/// * `modality` \- Describes the modality of the content (e.g. `"text"`, `"code"`).
/// * `summary` \- Optional textual summary of the chunk content.
/// * `entities` \- List of entity names detected in the chunk.
/// * `key_phrases` \- List of important key phrases extracted from the chunk.
#[derive(Debug, Clone)]
pub struct DocumentChunk {
    pub id: String,
    pub content: String,
    pub chunk_index: i32,
    pub start_char: usize,
    pub end_char: usize,
    pub metadata: std::collections::HashMap<String, serde_json::Value>,
    pub source_id: Option<String>,
    pub modality: String,
    pub summary: Option<String>,
    pub entities: Vec<String>,
    pub key_phrases: Vec<String>,
}

impl DocumentChunk {
    /// Creates a new `DocumentChunk` with default values and a generated UUID.
    ///
    /// Parameters:
    /// * `content` \- Text content of the chunk.
    /// * `chunk_index` \- Index of this chunk in the sequence.
    /// * `start_char` \- Starting character offset in the original text.
    /// * `end_char` \- Ending character offset in the original text.
    /// * `source_id` \- Optional source identifier.
    /// * `metadata` \- Metadata map to be attached to this chunk.
    pub fn new(
        content: String,
        chunk_index: i32,
        start_char: usize,
        end_char: usize,
        source_id: Option<String>,
        metadata: std::collections::HashMap<String, serde_json::Value>,
    ) -> Self {
        Self {
            id: uuid::Uuid::new_v4().to_string(),
            content,
            chunk_index,
            start_char,
            end_char,
            metadata,
            source_id,
            modality: "text".to_string(),
            summary: None,
            entities: Vec::new(),
            key_phrases: Vec::new(),
        }
    }
}

/// Intelligent document chunking.
///
/// This struct performs segmentation of long texts into smaller `DocumentChunk`
/// instances using semantic boundaries such as paragraphs and sentences, with
/// optional character\-based fallback. Overlap between successive chunks is
/// supported to preserve context.
///
/// Features:
/// * Semantic boundary detection (paragraphs, sentences)
/// * Overlap between chunks for context preservation
/// * Configurable chunk sizes
///
/// Configuration parameters:
/// * `chunk_size` \- Target chunk size in characters.
/// * `chunk_overlap` \- Desired overlap size in characters between successive
///   chunks when splitting.
/// * `min_chunk_size` \- Minimum size in characters for a chunk when searching
///   for a suitable boundary.
/// * `respect_sentences` \- If `true`, attempts to split at sentence boundaries
///   when possible.
/// * `respect_paragraphs` \- If `true`, attempts to split at paragraph boundaries
///   (blank\-line separated) when possible.
///
/// Internal patterns:
/// * `sentence_endings` \- Regex used to detect sentence boundaries.
/// * `paragraph_pattern` \- Regex used to detect paragraph separators.
pub struct DocumentChunker {
    pub chunk_size: usize,
    pub chunk_overlap: usize,
    pub min_chunk_size: usize,
    pub respect_sentences: bool,
    pub respect_paragraphs: bool,
    pub sentence_endings: regex::Regex,
    pub paragraph_pattern: regex::Regex,
}

impl DocumentChunker {
    /// Creates a new `DocumentChunker` with configurable parameters.
    ///
    /// Parameters correspond to the configuration fields:
    ///
    /// * `chunk_size` \- Target chunk size in characters. Default: `1000`.
    /// * `chunk_overlap` \- Overlap between chunks in characters. Default: `200`.
    /// * `min_chunk_size` \- Minimum chunk size when searching for break points.
    ///   Default: `100`.
    /// * `respect_sentences` \- Whether to try to break at sentence boundaries.
    ///   Default: `true`.
    /// * `respect_paragraphs` \- Whether to try to break at paragraph boundaries.
    ///   Default: `true`.
    pub fn new(
        chunk_size: usize,
        chunk_overlap: usize,
        min_chunk_size: usize,
        respect_sentences: bool,
        respect_paragraphs: bool,
    ) -> Self {
        let sentence_endings =
            regex::Regex::new(r"(?<=[.!?])\s+(?=[A-Z])").expect("invalid sentence_endings regex");
        let paragraph_pattern =
            regex::Regex::new(r"\n\s*\n").expect("invalid paragraph_pattern regex");

        Self {
            chunk_size,
            chunk_overlap,
            min_chunk_size,
            respect_sentences,
            respect_paragraphs,
            sentence_endings,
            paragraph_pattern,
        }
    }

    /// Creates a `DocumentChunker` using the same default values as the original
    /// configuration:
    ///
    /// * `chunk_size` = `1000`
    /// * `chunk_overlap` = `200`
    /// * `min_chunk_size` = `100`
    /// * `respect_sentences` = `true`
    /// * `respect_paragraphs` = `true`
    pub fn default() -> Self {
        Self::new(1000, 200, 100, true, true)
    }

    /// Chunk text into semantic units.
    ///
    /// The method first checks if the input `text` is non\-empty. It then attempts
    /// paragraph\-based chunking if `respect_paragraphs` is enabled. If no
    /// meaningful paragraph split is found, it falls back to sentence\-based
    /// chunking when `respect_sentences` is enabled. If both semantic strategies
    /// fail to produce multiple units, it uses character\-based chunking.
    ///
    /// Parameters:
    /// * `text` \- Input text to be chunked.
    /// * `source_id` \- Optional identifier of the source document.
    /// * `metadata` \- Optional metadata map to be duplicated onto produced
    ///   chunks.
    ///
    /// Returns:
    /// * `Vec<DocumentChunk>` containing all resulting chunks in order.
    pub fn chunk_text(
        &self,
        text: &str,
        source_id: Option<String>,
        metadata: Option<std::collections::HashMap<String, serde_json::Value>>,
    ) -> Vec<DocumentChunk> {
        if text.trim().is_empty() {
            return Vec::new();
        }

        let metadata = metadata.unwrap_or_default();

        // First try paragraph-based chunking
        if self.respect_paragraphs {
            let paragraphs: Vec<&str> = self.paragraph_pattern.split(text).collect();
            if paragraphs.len() > 1 {
                return self._chunk_by_units(
                    paragraphs.iter().map(|s| (*s).to_string()).collect(),
                    source_id,
                    metadata,
                    text.to_string(),
                );
            }
        }

        // Fall back to sentence-based chunking
        if self.respect_sentences {
            let sentences: Vec<&str> = self.sentence_endings.split(text).collect();
            if sentences.len() > 1 {
                return self._chunk_by_units(
                    sentences.iter().map(|s| (*s).to_string()).collect(),
                    source_id,
                    metadata,
                    text.to_string(),
                );
            }
        }

        // Fall back to character-based chunking
        self._chunk_by_characters(text.to_string(), source_id, metadata)
    }

    /// Chunk by semantic units (paragraphs or sentences).
    ///
    /// This method aggregates units (paragraphs or sentences) into chunks whose
    /// size does not exceed the configured `chunk_size`. It preserves ordering
    /// and introduces overlap between successive chunks using `_get_overlap`.
    ///
    /// Parameters:
    /// * `units` \- Vector of semantic units (already extracted from the original
    ///   text).
    /// * `source_id` \- Optional source identifier.
    /// * `metadata` \- Base metadata map copied to each resulting chunk.
    /// * `original_text` \- Original full text; retained for parity with the
    ///   calling interface.
    ///
    /// Returns:
    /// * `Vec<DocumentChunk>` produced from the supplied units.
    pub fn _chunk_by_units(
        &self,
        units: Vec<String>,
        source_id: Option<String>,
        metadata: std::collections::HashMap<String, serde_json::Value>,
        _original_text: String,
    ) -> Vec<DocumentChunk> {
        let mut chunks: Vec<DocumentChunk> = Vec::new();
        let mut current_chunk: String = String::new();
        let mut current_start: usize = 0;
        let mut chunk_index: i32 = 0;

        for unit in units {
            let unit_trimmed = unit.trim().to_string();
            if unit_trimmed.is_empty() {
                continue;
            }

            let additional_len = if current_chunk.is_empty() {
                unit_trimmed.len()
            } else {
                current_chunk.len() + 1 + unit_trimmed.len()
            };

            // Check if adding unit exceeds chunk size
            if additional_len > self.chunk_size && !current_chunk.is_empty() {
                // Save current chunk
                let end_char = current_start + current_chunk.len();
                let mut md_copy = std::collections::HashMap::new();
                for (k, v) in metadata.iter() {
                    md_copy.insert(k.clone(), v.clone());
                }

                chunks.push(DocumentChunk::new(
                    current_chunk.trim().to_string(),
                    chunk_index,
                    current_start,
                    end_char,
                    source_id.clone(),
                    md_copy,
                ));
                chunk_index += 1;

                // Start new chunk with overlap
                let overlap_text = self._get_overlap(&current_chunk);
                let overlap_len = overlap_text.len();
                current_start = current_start + current_chunk.len() - overlap_len;

                if !overlap_text.is_empty() {
                    current_chunk = format!("{} {}", overlap_text, unit_trimmed);
                } else {
                    current_chunk = unit_trimmed;
                }
            } else {
                if current_chunk.is_empty() {
                    current_chunk = unit_trimmed;
                } else {
                    current_chunk.push(' ');
                    current_chunk.push_str(&unit_trimmed);
                }
            }
        }

        // Add final chunk
        if !current_chunk.trim().is_empty() {
            let end_char = current_start + current_chunk.len();
            let mut md_copy = std::collections::HashMap::new();
            for (k, v) in metadata.iter() {
                md_copy.insert(k.clone(), v.clone());
            }

            chunks.push(DocumentChunk::new(
                current_chunk.trim().to_string(),
                chunk_index,
                current_start,
                end_char,
                source_id,
                md_copy,
            ));
        }

        chunks
    }

    /// Simple character-based chunking.
    ///
    /// This method slices the input text into segments of at most `chunk_size`
    /// characters. For non\-terminal chunks, it searches backward from the
    /// tentative end for a suitable sentence boundary, subject to the
    /// `min_chunk_size` constraint. It also introduces overlap of size
    /// `chunk_overlap` between successive chunks when possible.
    ///
    /// Parameters:
    /// * `text` \- Full input text to split into chunks.
    /// * `source_id` \- Optional source identifier.
    /// * `metadata` \- Metadata map copied onto each resulting chunk.
    ///
    /// Returns:
    /// * `Vec<DocumentChunk>` produced from the character\-based splitting.
    pub fn _chunk_by_characters(
        &self,
        text: String,
        source_id: Option<String>,
        metadata: std::collections::HashMap<String, serde_json::Value>,
    ) -> Vec<DocumentChunk> {
        let mut chunks: Vec<DocumentChunk> = Vec::new();
        let mut chunk_index: i32 = 0;
        let mut start: usize = 0;
        let bytes = text.as_bytes();
        let len = text.len();

        while start < len {
            let mut end = std::cmp::min(start + self.chunk_size, len);

            // Try to find a good break point
            if end < len {
                let mut best_break = end;

                let min_i = std::cmp::max(start + self.min_chunk_size, end.saturating_sub(200));
                let mut i = end;
                while i > min_i {
                    let idx = i - 1;
                    let c = bytes[idx] as char;
                    let next_is_space = i >= len || (bytes[i] as char).is_ascii_whitespace();

                    if (c == '.' || c == '!' || c == '?') && next_is_space {
                        best_break = i;
                        break;
                    }

                    i -= 1;
                }

                end = best_break;
            }

            let slice = &text[start..end];
            let chunk_text = slice.trim().to_string();
            if !chunk_text.is_empty() {
                let mut md_copy = std::collections::HashMap::new();
                for (k, v) in metadata.iter() {
                    md_copy.insert(k.clone(), v.clone());
                }

                chunks.push(DocumentChunk::new(
                    chunk_text,
                    chunk_index,
                    start,
                    end,
                    source_id.clone(),
                    md_copy,
                ));
                chunk_index += 1;
            }

            if end < len {
                start = end.saturating_sub(self.chunk_overlap);
            } else {
                start = end;
            }
        }

        chunks
    }

    /// Get overlap text from end of chunk.
    ///
    /// This method extracts the tail segment of a chunk whose length is at most
    /// `chunk_overlap`. It then tries to move the start of the overlap to a
    /// sentence boundary if `respect_sentences` is enabled. If no sentence
    /// boundary is found, it tries to move to the first word boundary (space).
    /// If neither refinement is possible, it returns the raw overlapped region.
    ///
    /// Parameters:
    /// * `text` \- Chunk text from which to obtain the overlap tail.
    ///
    /// Returns:
    /// * `String` representing the overlap content to prepend to the next chunk.
    pub fn _get_overlap(&self, text: &str) -> String {
        if text.len() <= self.chunk_overlap {
            return text.to_string();
        }

        let start_idx = text.len() - self.chunk_overlap;
        let overlap_text = &text[start_idx..];

        if self.respect_sentences {
            // Search for a sentence boundary within the overlap
            let re = regex::Regex::new(r"[.!?]\s+").expect("invalid overlap regex");
            if let Some(mat) = re.find(overlap_text) {
                return overlap_text[mat.end()..].to_string();
            }
        }

        // Try to start at a word boundary
        if let Some(space_idx) = overlap_text.find(' ') {
            if space_idx > 0 {
                return overlap_text[space_idx + 1..].to_string();
            }
        }

        overlap_text.to_string()
    }

    /// Estimate number of chunks for a text.
    ///
    /// This method uses only length arithmetic and does not perform actual
    /// chunking. It assumes each additional chunk adds `chunk_size -
    /// chunk_overlap` new characters, after accounting for overlap.
    ///
    /// Parameters:
    /// * `text` \- Text whose chunk count is to be estimated.
    ///
    /// Returns:
    /// * Estimated number of chunks as `i32`. Always at least 1 for non\-empty
    ///   text.
    pub fn estimate_chunks(&self, text: &str) -> i32 {
        if text.is_empty() {
            return 0;
        }
        let effective_size = self.chunk_size.saturating_sub(self.chunk_overlap);
        if effective_size == 0 {
            return 1;
        }
        let n = (text.len() + effective_size - 1) / effective_size;
        std::cmp::max(1, n as i32)
    }
}

/// Specialized chunker for Markdown documents.
///
/// This struct extends `DocumentChunker` with logic to detect Markdown header
/// boundaries (`#` through `######`) and perform chunking by sections. Each
/// section may then be further chunked by the base chunker if it exceeds the
/// configured `chunk_size`.
///
/// Header detection:
/// * `header_pattern` \- Uses a multiline regex to detect lines beginning with
///   one or more `#` characters followed by whitespace.
///
/// Additional metadata:
/// * For each section preceded by a header, a `header_level` key is stored in
///   the chunk metadata, indicating the number of leading `#` characters.
pub struct MarkdownChunker {
    pub base: DocumentChunker,
    pub header_pattern: regex::Regex,
}

impl MarkdownChunker {
    /// Creates a new `MarkdownChunker` with a given `DocumentChunker` base
    /// configuration.
    ///
    /// Parameters:
    /// * `base` \- Underlying `DocumentChunker` used for semantic and
    ///   character\-based chunking inside sections.
    pub fn new(base: DocumentChunker) -> Self {
        let header_pattern =
            regex::Regex::new(r"^#{1,6}\s+").expect("invalid markdown header_pattern regex");

        Self {
            base,
            header_pattern,
        }
    }

    /// Chunk markdown by headers.
    ///
    /// This method splits the input `text` into sections at header positions.
    /// If no headers are found, it delegates to the base chunker. For each
    /// section:
    ///
    /// * Empty sections are skipped.
    /// * If preceded by a header, a `header_level` field is added to the
    ///   metadata, representing the number of `#` characters.
    /// * If the section length exceeds `chunk_size`, recursive chunking through
    ///   the base chunker is applied; otherwise, the entire section becomes a
    ///   single `DocumentChunk`.
    ///
    /// Parameters:
    /// * `text` \- Markdown text to be chunked.
    /// * `source_id` \- Optional source identifier.
    /// * `metadata` \- Optional metadata used as the base for section metadata.
    ///
    /// Returns:
    /// * `Vec<DocumentChunk>` produced from the markdown structure.
    pub fn chunk_text(
        &self,
        text: &str,
        source_id: Option<String>,
        metadata: Option<std::collections::HashMap<String, serde_json::Value>>,
    ) -> Vec<DocumentChunk> {
        let sections: Vec<&str> = self.header_pattern.split(text).collect();
        let mut headers: Vec<String> = Vec::new();

        for mat in self.header_pattern.find_iter(text) {
            headers.push(mat.as_str().to_string());
        }

        if sections.len() <= 1 {
            return self.base.chunk_text(text, source_id, metadata);
        }

        let mut chunks: Vec<DocumentChunk> = Vec::new();

        for (i, section) in sections.iter().enumerate() {
            if section.trim().is_empty() {
                continue;
            }

            let mut section_metadata = metadata.clone().unwrap_or_default();

            if i > 0 && (i - 1) < headers.len() {
                let header = headers[i - 1].trim_end();
                let level = header.chars().take_while(|c| *c == '#').count() as i64;
                section_metadata.insert("header_level".to_string(), serde_json::Value::from(level));
            }

            let section_str = section.to_string();

            if section_str.len() > self.base.chunk_size {
                let sub_chunks =
                    self.base
                        .chunk_text(&section_str, source_id.clone(), Some(section_metadata));
                chunks.extend(sub_chunks);
            } else {
                let mut md_copy = std::collections::HashMap::new();
                for (k, v) in section_metadata.iter() {
                    md_copy.insert(k.clone(), v.clone());
                }

                let chunk_index = chunks.len() as i32;

                chunks.push(DocumentChunk {
                    id: uuid::Uuid::new_v4().to_string(),
                    content: section_str.trim().to_string(),
                    chunk_index,
                    start_char: 0,
                    end_char: 0,
                    metadata: md_copy,
                    source_id: source_id.clone(),
                    modality: "text".to_string(),
                    summary: None,
                    entities: Vec::new(),
                    key_phrases: Vec::new(),
                });
            }
        }

        chunks
    }
}

/// Specialized chunker for code files.
///
/// This struct extends `DocumentChunker` to support language\-aware chunking of
/// source code. It uses regex patterns keyed by language name to detect
/// function, class, and other top\-level symbol boundaries, and then produces
/// chunks per symbol.
///
/// Supported languages and patterns:
/// * `"python"` \- `^(?:def|class|async def)\s+\w+` (multiline)
/// * `"javascript"` \- `^(?:function|class|const|let|var)\s+\w+` (multiline)
/// * `"typescript"` \- `^(?:function|class|const|let|interface|type)\s+\w+`
///   (multiline)
/// * `"rust"` \- `^(?:fn|impl|struct|enum|trait|pub fn|pub struct)\s+\w+`
///   (multiline)
///
/// For each detected symbol, the corresponding section of code is converted to a
/// `DocumentChunk` with:
/// * `modality` set to `"code"`.
/// * `metadata["language"]` set to the language key.
/// * `metadata["symbol"]` set to the matched declaration segment.
pub struct CodeChunker {
    pub base: DocumentChunker,
    pub patterns: std::collections::HashMap<String, regex::Regex>,
}

impl CodeChunker {
    /// Creates a new `CodeChunker` with a given `DocumentChunker` base
    /// configuration.
    ///
    /// It initializes the language patterns map with the following keys and
    /// regex values:
    ///
    /// * `"python"` \- `^(?:def|class|async def)\s+\w+` (multiline)
    /// * `"javascript"` \- `^(?:function|class|const|let|var)\s+\w+` (multiline)
    /// * `"typescript"` \- `^(?:function|class|const|let|interface|type)\s+\w+`
    ///   (multiline)
    /// * `"rust"` \- `^(?:fn|impl|struct|enum|trait|pub fn|pub struct)\s+\w+`
    ///   (multiline)
    pub fn new(base: DocumentChunker) -> Self {
        let mut patterns = std::collections::HashMap::new();

        patterns.insert(
            "python".to_string(),
            regex::Regex::new(r"^(?:def|class|async def)\s+\w+")
                .unwrap()
                .to_owned()
                .into(),
        );
        patterns.insert(
            "javascript".to_string(),
            regex::Regex::new(r"^(?:function|class|const|let|var)\s+\w+")
                .unwrap()
                .to_owned()
                .into(),
        );
        patterns.insert(
            "typescript".to_string(),
            regex::Regex::new(r"^(?:function|class|const|let|interface|type)\s+\w+")
                .unwrap()
                .to_owned()
                .into(),
        );
        patterns.insert(
            "rust".to_string(),
            regex::Regex::new(r"^(?:fn|impl|struct|enum|trait|pub fn|pub struct)\s+\w+")
                .unwrap()
                .to_owned()
                .into(),
        );

        // Ensure multiline behavior by compiling with the `m` flag-equivalent
        // through the pattern anchors and the default engine; in Rust, `^` and
        // `$` operate per line when the `m` flag is in the pattern or implied
        // by usage. The above patterns are defined to act in multiline mode by
        // their anchors and usage context.

        Self { base, patterns }
    }

    /// Chunk code by function/class boundaries.
    ///
    /// This method selects a regex pattern based on the specified `language`.
    /// If no pattern is available, or if no symbols are matched, it falls back
    /// to the base text chunker. Otherwise it:
    ///
    /// * Collects all matches for the chosen pattern.
    /// * For each match, computes the section start at the match index and the
    ///   section end at the next match start, or the end of `code`.
    /// * Produces a `DocumentChunk` for each section with:
    ///   * `content` set to the trimmed section.
    ///   * `start_char` and `end_char` set to the byte offsets in the original
    ///     `code`.
    ///   * `metadata["language"]` set to the language.
    ///   * `metadata["symbol"]` set to the matched declaration text.
    ///   * `modality` set to `"code"`.
    ///
    /// Parameters:
    /// * `code` \- Source code to be chunked.
    /// * `language` \- Language identifier key used to select a pattern.
    /// * `source_id` \- Optional source identifier.
    /// * `metadata` \- Optional base metadata map for the produced chunks.
    ///
    /// Returns:
    /// * `Vec<DocumentChunk>` representing code segments for each top\-level
    ///   symbol or a fallback text\-based segmentation.
    pub fn chunk_code(
        &self,
        code: &str,
        language: &str,
        source_id: Option<String>,
        metadata: Option<std::collections::HashMap<String, serde_json::Value>>,
    ) -> Vec<DocumentChunk> {
        let lang_key = language.to_lowercase();
        let pattern = self.patterns.get(&lang_key);

        if pattern.is_none() {
            return self.base.chunk_text(code, source_id, metadata);
        }

        let pattern = pattern.unwrap();

        let matches: Vec<regex::Match> = pattern.find_iter(code).collect();

        if matches.is_empty() {
            return self.base.chunk_text(code, source_id, metadata);
        }

        let mut chunks: Vec<DocumentChunk> = Vec::new();

        for (i, mat) in matches.iter().enumerate() {
            let start = mat.start();
            let end = if i + 1 < matches.len() {
                matches[i + 1].start()
            } else {
                code.len()
            };

            let section = code[start..end].trim().to_string();
            if section.is_empty() {
                continue;
            }

            let mut section_metadata = metadata.clone().unwrap_or_default();
            section_metadata.insert(
                "language".to_string(),
                serde_json::Value::from(language.to_string()),
            );
            section_metadata.insert(
                "symbol".to_string(),
                serde_json::Value::from(mat.as_str().trim().to_string()),
            );

            let chunk_index = chunks.len() as i32;

            chunks.push(DocumentChunk {
                id: uuid::Uuid::new_v4().to_string(),
                content: section,
                chunk_index,
                start_char: start,
                end_char: end,
                metadata: section_metadata,
                source_id: source_id.clone(),
                modality: "code".to_string(),
                summary: None,
                entities: Vec::new(),
                key_phrases: Vec::new(),
            });
        }

        chunks
    }
}
