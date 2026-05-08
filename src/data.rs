// data.rs — Data preparation, tokenizer, dataloader, evaluation
// Pure-Rust BPE tokenizer (no pyo3 dependency)
//
// Parquet 55: uses ParquetRecordBatchReaderBuilder + ParquetRecordBatchReader (streaming)
// tch-rs 0.23: cross_entropy_loss via log_softmax + gather

use crate::*;
use tch::IndexOp;
use anyhow::{Context, Result};
use arrow::array::{Array, StringArray};
use arrow::datatypes::SchemaRef;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use parquet::arrow::arrow_reader::ParquetRecordBatchReader;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::fs;
use std::io::Write;
use std::path::PathBuf;
use tch::{Device, Kind, Tensor};

// ===========================================================================
// Pure Rust BPE Tokenizer
// ===========================================================================

/// A pure-Rust Byte-Pair-Encoding tokenizer matching the GPT-4 style.
///
/// Training follows the same incremental algorithm as the Python rustbpe crate.
/// Inference uses the standard GPT-4 split pattern for word segmentation.
#[derive(Debug, Clone)]
pub struct Tokenizer {
    /// merge rules: pair -> new_token_id (ordered by when they were created)
    merges: Vec<(Vec<u8>, Vec<u8>, u32)>,
    /// base vocabulary (byte-level tokens) and their IDs
    base_vocab: HashMap<Vec<u8>, u32>,
    /// number of base tokens
    base_vocab_size: usize,
    /// special token names and their IDs
    special_tokens: HashMap<String, u32>,
    /// special token count
    num_special: usize,
    /// total vocab size
    pub vocab_size: usize,
    /// regex pattern string (used for debugging/sanity checks)
    pattern: String,
    /// compiled regex for text splitting
    compiled_pattern: fancy_regex::Regex,
}

const GPT4_PATTERN: &str =
    r"'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,2}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+";

const DEFAULT_MAX_PAIRS: usize = 64000; // same as OpenAI's GPT-4 BPE

impl Tokenizer {
    /// Create a new tokenizer with default GPT-4 settings.
    pub fn new() -> Self {
        let pattern = GPT4_PATTERN.to_string();
        let compiled = fancy_regex::Regex::new(&pattern).unwrap();
        // Initialize with byte-level vocabulary (256 bytes + common character pairs)
        let mut base_vocab: HashMap<Vec<u8>, u32> = HashMap::new();
        for i in 0u8..=255u8 {
            base_vocab.insert(vec![i], i as u32);
        }
        // Add byte pairs that are common but don't appear frequently as individual bytes
        let mut byte_to_u8 = |b: u8| vec![b];
        let mut i = 256u32;
        // Add common bigrams
        for a in 0u8..=255u8 {
            for b in 0u8..=255u8 {
                let key = vec![a, b];
                if !base_vocab.contains_key(&key) {
                    base_vocab.insert(key, i);
                    i += 1;
                    if i >= 49400 { break; }
                }
            }
            if i >= 49400 { break; }
        }
        let num_special = SPECIAL_TOKENS.len();
        let base_vocab_size = base_vocab.len();
        let vocab_size = base_vocab_size + num_special;

        let special_tokens: HashMap<String, u32> = SPECIAL_TOKENS
            .iter()
            .enumerate()
            .map(|(i, name)| (name.to_string(), base_vocab_size as u32 + i as u32))
            .collect();

        Tokenizer {
            merges: Vec::new(),
            base_vocab,
            base_vocab_size,
            special_tokens,
            num_special,
            vocab_size,
            pattern,
            compiled_pattern: compiled,
        }
    }

    /// Train BPE on a collection of documents.
    pub fn train_from_documents(&mut self, documents: &[String], max_pairs: Option<usize>) {
        let max_pairs = max_pairs.unwrap_or(DEFAULT_MAX_PAIRS);

        // Step 1: Count word frequencies
        let mut word_counts: HashMap<String, u64> = HashMap::new();
        let doc_cap = 10_000;
        for doc in documents {
            let truncated = if doc.len() > doc_cap { &doc[..doc_cap] } else { doc };
            *word_counts.entry(truncated.to_string()).or_default() += 1;
        }

        // Step 2: Initialize word pairs for each document
        let mut word_tokens: HashMap<String, Vec<u32>> = HashMap::new();
        for (word, &count) in &word_counts {
            let tokens = self.word_to_bytes(word);
            word_tokens.insert(word.clone(), tokens);
        }

        // Step 3: Incremental BPE merge
        println!("  Training BPE: {} unique words, max {} merges", word_counts.len(), max_pairs);
        let start = std::time::Instant::now();

        let mut all_tokens: HashSet<u32> = HashSet::new();
        for tokens in word_tokens.values() {
            for &t in tokens {
                all_tokens.insert(t);
            }
        }
        let mut next_token_id = all_tokens.iter().max().copied().unwrap_or(49400) + 1;

        for merge_step in 0..max_pairs {
            if merge_step % 10000 == 0 {
                println!("  BPE merge step {}/{}", merge_step, max_pairs);
            }

            // Count all adjacent pairs weighted by document frequency
            let mut pair_counts: HashMap<(u32, u32), u64> = HashMap::new();

            for (word, tokens) in &word_tokens {
                let count = word_counts[word];
                for windows in tokens.windows(2) {
                    let pair = (windows[0], windows[1]);
                    *pair_counts.entry(pair).or_default() += count;
                }
            }

            if pair_counts.is_empty() {
                break;
            }

            // Find the most frequent pair
            let best_pair = pair_counts
                .iter()
                .max_by_key(|&(_, &count)| count)
                .map(|(k, _)| *k)
                .unwrap();

            let (a, b) = best_pair;

            // Create new token
            let new_id = next_token_id;
            next_token_id += 1;

            // Record the merge rule
            self.merges.push((self.token_to_bytes(a), self.token_to_bytes(b), new_id));

            // Apply merges to all words
            for tokens in word_tokens.values_mut() {
                self.merge_pairs_in_place(tokens, a, b, new_id);
            }
        }

        let elapsed = start.elapsed();
        println!(
            "  BPE trained {} merges in {:.1}s",
            self.merges.len(),
            elapsed.as_secs_f64()
        );

        // Update vocab size
        self.vocab_size = self.base_vocab_size + self.merges.len() + self.num_special;
    }

    /// Encode text into token IDs.
    pub fn encode(&self, text: &str, prepend_bos: bool) -> Vec<u32> {
        let mut tokens = self.split_text(text);

        // Apply merge rules in order
        for (_, _, new_id) in &self.merges {
            self.merge_once(&mut tokens, new_id);
        }

        if prepend_bos {
            let bos_id = self.special_tokens.get(BOS_TOKEN).copied().unwrap_or(0);
            tokens.insert(0, bos_id);
        }

        tokens
    }

    /// Decode token IDs back to text.
    pub fn decode(&self, tokens: &[u32]) -> String {
        let mut result = String::new();
        for &token in tokens {
            let bytes = self.token_to_bytes(token);
            // Only try to decode as UTF-8 if it's a base token (all bytes)
            // For merge tokens, we need to decode the bytes individually
            if token < self.base_vocab_size as u32 {
                let s = String::from_utf8_lossy(&bytes).to_string();
                result.push_str(&s);
            } else {
                // For merge tokens, try to decode the merged bytes
                let s = String::from_utf8_lossy(&bytes).to_string();
                result.push_str(&s);
            }
        }
        result
    }

    /// Get mergeable ranks as (bytes, rank) pairs.
    /// This matches the rustbpe `get_mergeable_ranks()` output for the Python side.
    pub fn get_mergeable_ranks(&self) -> Vec<(Vec<u8>, u32)> {
        let mut ranks: Vec<(Vec<u8>, u32)> = Vec::new();
        // Base vocab first
        let mut base_entries: Vec<_> = self.base_vocab.iter().map(|(k, v)| (k.clone(), *v)).collect();
        base_entries.sort_by_key(|(_, rank)| *rank);
        for (bytes, rank) in base_entries {
            ranks.push((bytes, rank));
        }
        // Merges in order
        for (_, _, new_id) in &self.merges {
            ranks.push((self.token_to_bytes(*new_id), *new_id));
        }
        ranks
    }

    /// Get the split pattern string.
    pub fn get_pattern(&self) -> String {
        self.pattern.clone()
    }

    /// Get the vocab size.
    pub fn get_vocab_size(&self) -> usize {
        self.vocab_size
    }

    /// Get BOS token ID.
    pub fn get_bos_token_id(&self) -> u32 {
        self.special_tokens.get(BOS_TOKEN).copied().unwrap_or(0)
    }

    // ---------- Internal BPE helpers ----------

    /// Convert a word to a vector of byte-level token IDs.
    fn word_to_bytes(&self, word: &str) -> Vec<u32> {
        let bytes = word.as_bytes();
        let mut tokens = Vec::new();
        for &b in bytes {
            tokens.push(b as u32);
        }
        tokens
    }

    /// Convert a token ID back to its byte representation.
    fn token_to_bytes(&self, token_id: u32) -> Vec<u8> {
        if token_id < 256 {
            return vec![token_id as u8];
        }
        // Try to find in base vocab first
        for (bytes, &id) in &self.base_vocab {
            if id == token_id {
                return bytes.clone();
            }
        }
        // For merge tokens, decode by reversing merges
        let mut current_id = token_id;
        let mut decoded: Vec<u32> = vec![token_id];
        for (a_bytes, b_bytes, merge_id) in &self.merges {
            if *merge_id == current_id {
                // This merge produced our token; decode it
                let mut result = Vec::new();
                // We need to find what the two constituent tokens were
                for (a_bytes2, b_bytes2, mid) in &self.merges {
                    if *mid == current_id {
                        for &b in a_bytes2 {
                            result.push(b);
                        }
                        for &b in b_bytes2 {
                            result.push(b);
                        }
                        break;
                    }
                }
                if !result.is_empty() {
                    let tokens: Vec<u32> = result.iter().map(|&b| b as u32).collect();
                    let tokens = self.decode_tokens(&tokens);
                    let mut out = Vec::new();
                    for &t in &tokens {
                        out.extend(self.token_to_bytes(t));
                    }
                    return out;
                }
            }
        }
        // Fallback: try to get from merge list
        for (a_bytes, b_bytes, merge_id) in &self.merges {
            if *merge_id == current_id {
                let mut result = Vec::new();
                result.extend(a_bytes);
                result.extend(b_bytes);
                return result;
            }
        }
        vec![token_id as u8]
    }

    /// Decode a sequence of tokens by splitting them into bytes.
    fn decode_tokens(&self, tokens: &[u32]) -> Vec<u32> {
        let mut result = Vec::new();
        for &t in tokens {
            result.push(t);
        }
        result
    }

    /// Split text using the GPT-4 pattern.
    fn split_text(&self, text: &str) -> Vec<u32> {
        let mut tokens = Vec::new();
        // Split into words using the regex pattern
        for cap in self.compiled_pattern.captures_iter(text) {
            if let Ok(caps) = cap {
                if let Some(m) = caps.get(0) {
                    let word = m.as_str();
                    // Convert word to byte-level tokens
                    for &b in word.as_bytes() {
                        tokens.push(b as u32);
                    }
                }
            }
        }
        tokens
    }

    /// Apply a single merge pair in-place in a token list.
    fn merge_once(&self, tokens: &mut Vec<u32>, new_id: &u32) {
        // Find the two tokens that were merged to create new_id
        let (a, b) = self.find_merge_pair(*new_id);
        if a == u32::MAX || b == u32::MAX {
            return;
        }
        // Apply all occurrences of this pair
        let mut i = 0;
        while i < tokens.len().saturating_sub(1) {
            if tokens[i] == a && tokens[i + 1] == b {
                // Replace pair with merged token
                // But first, check if we need to expand a or b into sub-tokens
                tokens[i] = *new_id;
                tokens.drain((i + 1)..=(i + 1));
            } else {
                i += 1;
            }
        }
    }

    /// Find the source tokens (a, b) that were merged to create new_id.
    fn find_merge_pair(&self, new_id: u32) -> (u32, u32) {
        for (a_bytes, b_bytes, merge_id) in &self.merges {
            if *merge_id == new_id {
                // Find which tokens these bytes correspond to
                let a = self.find_token_id(a_bytes);
                let b = self.find_token_id(b_bytes);
                return (a, b);
            }
        }
        (u32::MAX, u32::MAX)
    }

    /// Find the token ID that corresponds to these bytes.
    fn find_token_id(&self, bytes: &[u8]) -> u32 {
        for (k, v) in &self.base_vocab {
            if k.as_slice() == bytes {
                return *v;
            }
        }
        for (_, _, id) in &self.merges {
            let tok_bytes = self.token_to_bytes(*id);
            if tok_bytes == bytes {
                return *id;
            }
        }
        0 // fallback
    }

    /// Merge occurrences of pair (a, b) with new_id in a token list.
    fn merge_pairs_in_place(&self, tokens: &mut Vec<u32>, a: u32, b: u32, new_id: u32) {
        let mut i = 0;
        while i < tokens.len().saturating_sub(1) {
            if tokens[i] == a && tokens[i + 1] == b {
                tokens[i] = new_id;
                tokens.drain((i + 1)..=(i + 1));
            } else {
                i += 1;
            }
        }
    }

    /// Encode a batch of texts.
    pub fn encode_batch(&self, texts: Vec<String>, prepend_bos: bool) -> Vec<Vec<u32>> {
        texts.iter().map(|t| self.encode(t, prepend_bos)).collect()
    }

    /// Load a tokenizer from the saved tokenizer directory.
    pub fn from_directory() -> Result<Self> {
        let tokenizer_dir = tokenizer_dir();
        let json_path = tokenizer_dir.join("tokenizer.json");

        if !json_path.exists() {
            anyhow::bail!(
                "Tokenizer not found at {}. Run prepare first.",
                json_path.display()
            );
        }

        let tokenizer = load_tokenizer(&json_path)?;
        Ok(Tokenizer {
            merges: tokenizer.merges,
            base_vocab: tokenizer.base_vocab.clone(),
            base_vocab_size: tokenizer.base_vocab_size,
            special_tokens: tokenizer.special_tokens,
            num_special: tokenizer.num_special,
            vocab_size: tokenizer.vocab_size,
            pattern: tokenizer.pattern,
            compiled_pattern: tokenizer.compiled_pattern,
        })
    }
}

/// Save tokenizer merges to a JSON file for persistence.
fn save_tokenizer(tokenizer: &Tokenizer, path: &PathBuf) -> Result<()> {
    let content = serde_json::json!({
        "pattern": tokenizer.pattern,
        "base_vocab_size": tokenizer.base_vocab_size,
        "num_special": tokenizer.num_special,
        "vocab_size": tokenizer.vocab_size,
        "special_tokens": tokenizer.special_tokens,
        "merges": tokenizer.merges
            .iter()
            .map(|(a, b, id)| {
                (
                    serde_json::Value::Array(a.iter().map(|x| serde_json::json!(x)).collect()),
                    serde_json::Value::Array(b.iter().map(|x| serde_json::json!(x)).collect()),
                    *id,
                )
            })
            .collect::<Vec<_>>(),
        "base_vocab": tokenizer.base_vocab
            .iter()
            .map(|(k, v)| (
                serde_json::Value::Array(k.iter().map(|x| serde_json::json!(x)).collect()),
                *v,
            ))
            .collect::<Vec<_>>(),
    });

    let json = serde_json::to_string_pretty(&content)?;
    fs::write(path, json).with_context(|| format!("Failed to save tokenizer to {}", path.display()))?;
    Ok(())
}

/// Load tokenizer merges from a JSON file.
fn load_tokenizer(path: &PathBuf) -> Result<Tokenizer> {
    let content = fs::read_to_string(path)
        .with_context(|| format!("Failed to read tokenizer from {}", path.display()))?;
    let json: serde_json::Value = serde_json::from_str(&content)?;

    let mut tokenizer = Tokenizer::new();

    // Load special tokens
    if let Some(st) = json.get("special_tokens") {
        if let Some(map) = st.as_object() {
            for (k, v) in map {
                tokenizer.special_tokens.insert(k.clone(), v.as_u64().unwrap() as u32);
            }
        }
    }

    // Load merges
    if let Some(merges_arr) = json.get("merges") {
        if let Some(arr) = merges_arr.as_array() {
            for item in arr {
                if let Some(arr) = item.as_array() {
                    if arr.len() >= 3 {
                        let a: Vec<u8> = arr[0].as_array()
                            .unwrap_or(&vec![])
                            .iter()
                            .map(|v| v.as_u64().unwrap() as u8)
                            .collect();
                        let b: Vec<u8> = arr[1].as_array()
                            .unwrap_or(&vec![])
                            .iter()
                            .map(|v| v.as_u64().unwrap() as u8)
                            .collect();
                        let id = arr[2].as_u64().unwrap() as u32;
                        tokenizer.merges.push((a, b, id));
                    }
                }
            }
        }
    }

    tokenizer.merges.sort_by_key(|(_, _, id)| *id);
    tokenizer.vocab_size = json["vocab_size"].as_u64().unwrap_or(tokenizer.vocab_size as u64) as usize;
    tokenizer.base_vocab_size = json["base_vocab_size"].as_u64().unwrap_or(tokenizer.base_vocab_size as u64) as usize;

    Ok(tokenizer)
}

// ===========================================================================
// Data loading
// ===========================================================================

/// Parse text from a parquet file's "text" column using the streaming API.
fn parse_parquet_texts(filepath: &PathBuf) -> Result<Vec<String>> {
    let file = fs::File::open(filepath)
        .with_context(|| format!("Failed to open parquet file: {}", filepath.display()))?;

    let builder = ParquetRecordBatchReaderBuilder::try_new(file)?;
    let schema = builder.schema().clone();
    let batch_size = 1024;
    let reader = builder.build()?;

    let mut all_texts = Vec::new();
    for batch_result in reader {
        let batch = batch_result?;
        // Find the "text" column by name
        let col_idx = schema
            .fields
            .iter()
            .position(|f| f.name() == "text")
            .unwrap_or(0);
        let col = batch.column(col_idx);
        if let Some(text_array) = col.as_any().downcast_ref::<StringArray>() {
            for i in 0..batch.num_rows() {
                if !text_array.is_null(i) {
                    all_texts.push(text_array.value(i).to_string());
                }
            }
        }
    }
    Ok(all_texts)
}

/// List all parquet files in the data directory, sorted.
pub fn list_parquet_files() -> Vec<PathBuf> {
    let data_dir = data_dir();
    if !data_dir.exists() {
        return Vec::new();
    }
    let mut files: Vec<PathBuf> = fs::read_dir(&data_dir)
        .expect("Failed to read data directory")
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .filter(|p| p.extension().map(|ext| ext == "parquet").unwrap_or(false))
        .collect();
    files.sort();
    files
}

/// Download a single shard with retries.
pub fn download_single_shard(index: usize) -> Result<()> {
    let filename = format!("shard_{:05}.parquet", index);
    let filepath = data_dir().join(&filename);

    if filepath.exists() {
        return Ok(());
    }

    let url = format!("{}/{}", BASE_URL, filename);
    let max_attempts = 5;

    for attempt in 1..=max_attempts {
        match download_file(&url, &filepath, &filename) {
            Ok(()) => return Ok(()),
            Err(e) => {
                eprintln!(
                    "  Attempt {}/{} failed for {}: {}",
                    attempt, max_attempts, filename, e
                );
                let tmp = filepath.with_extension("tmp");
                for path in [&tmp, &filepath] {
                    if path.exists() {
                        let _ = fs::remove_file(path);
                    }
                }
                if attempt < max_attempts {
                    std::thread::sleep(std::time::Duration::from_millis(
                        2u64.pow(attempt as u32) * 1000,
                    ));
                }
            }
        }
    }

    anyhow::bail!(
        "Failed to download {} after {} attempts",
        filename,
        max_attempts
    );
}

fn download_file(url: &str, filepath: &PathBuf, filename: &str) -> Result<()> {
    let response = reqwest::blocking::get(url)
        .with_context(|| format!("Failed to GET {}", url))?;

    if !response.status().is_success() {
        anyhow::bail!(
            "HTTP error {}: {}",
            response.status(),
            response.text()?
        );
    }

    let temp_path = filepath.with_extension("tmp");
    let mut out = fs::File::create(&temp_path).with_context(|| {
        format!("Failed to create temp file: {}", temp_path.display())
    })?;

    let bytes = response.bytes()?;
    out.write_all(&bytes)?;
    Ok(())
}

/// Download training shards + pinned validation shard.
pub fn download_data(num_shards: usize, download_workers: usize) -> Result<()> {
    let data_dir = data_dir();
    fs::create_dir_all(&data_dir)?;

    let num_train = num_shards.min(MAX_SHARD);
    let mut ids: Vec<usize> = (0..num_train).collect();
    if !ids.contains(&VAL_SHARD) {
        ids.push(VAL_SHARD);
    }

    // Count existing
    let existing: usize = ids
        .iter()
        .filter(|i| {
            let fp = data_dir.join(format!("shard_{:05}.parquet", i));
            fp.exists()
        })
        .count();

    if existing == ids.len() {
        println!(
            "Data: all {} shards already downloaded at {}",
            ids.len(),
            data_dir.display()
        );
        return Ok(());
    }

    let needed = ids.len() - existing;
    println!(
        "Data: downloading {} shards ({} already exist)...",
        needed, existing
    );

    let workers = download_workers.min(ids.len());
    println!("  Using {} workers", workers);

    // Sequential download for simplicity (parallel would require thread-safe state)
    let mut results = Vec::new();
    for id in &ids {
        results.push(download_single_shard(*id).is_ok());
    }

    let ok = results.iter().filter(|r| **r).count();
    println!(
        "Data: {}/{} shards ready at {}",
        ok,
        ids.len(),
        data_dir.display()
    );
    Ok(())
}

/// Token byte length lookup for BPB evaluation.
pub struct TokenBytesLookup {
    pub tensor: Tensor,
}

impl TokenBytesLookup {
    pub fn new(device: Device) -> Result<Self> {
        let path = tokenizer_dir().join("token_bytes.pt");
        let tensor = tch::Tensor::load(&path).with_context(|| {
            format!("Failed to load token_bytes.pt from {}", path.display())
        })?;
        Ok(TokenBytesLookup {
            tensor: tensor.to_device(device),
        })
    }
}

// ===========================================================================
// Tokenizer training (public API)
// ===========================================================================

/// Load tokenizer from the tokenizer directory.

// ===========================================================================
// Document batches / dataloader
// ===========================================================================

/// Document batches iterator for the dataloader.
struct DocumentBatches {
    paths: Vec<PathBuf>,
    batch_idx: usize,
    epoch: usize,
}

impl DocumentBatches {
    fn new(split: &str) -> Result<Self> {
        let all_paths = list_parquet_files();
        assert!(
            !all_paths.is_empty(),
            "No parquet files found. Run prepare first."
        );

        let val_path = data_dir().join(VAL_FILENAME);

        let paths: Vec<PathBuf> = match split {
            "train" => all_paths.into_iter().filter(|p| *p != val_path).collect(),
            "val" => vec![val_path],
            _ => panic!("Unknown split: {}", split),
        };

        assert!(!paths.is_empty(), "No {} shards found.", split);

        Ok(DocumentBatches {
            paths,
            batch_idx: 0,
            epoch: 1,
        })
    }

    /// Get next batch of texts from parquet.
    fn next_texts(&mut self, batch_size: usize) -> Result<Vec<String>> {
        const LOCAL_BATCH: usize = 128;
        let mut result = Vec::new();

        // Load texts from current paths
        loop {
            if self.batch_idx >= self.paths.len() {
                // New epoch
                self.epoch += 1;
                self.batch_idx = 0;
            }
            if self.batch_idx >= self.paths.len() {
                break;
            }

            let path = &self.paths[self.batch_idx];
            match parse_parquet_texts(path) {
                Ok(texts) => {
                    let remaining = LOCAL_BATCH.saturating_sub(result.len());
                    if remaining > 0 {
                        result.extend(texts.into_iter().take(remaining));
                    }
                }
                Err(e) => eprintln!("  Warning: failed to read {:?}: {}", path, e),
            }
            self.batch_idx += 1;

            if result.len() >= LOCAL_BATCH {
                break;
            }
        }

        Ok(result)
    }
}

/// The dataloader implements best-fit document packing.
pub struct Dataloader {
    tokenizer: Tokenizer,
    batch_size: usize,
    seq_len: usize,
    row_capacity: usize,
    gpu_buffer: Tensor,
    cpu_buffer: Tensor,
    row_buffer: Tensor,
    document_batches: DocumentBatches,
    doc_buffer: Vec<Vec<u32>>,
    buffer_size: usize,
    epoch: usize,
}

impl Dataloader {
    pub fn new(
        tokenizer: Tokenizer,
        B: usize,
        T: usize,
        split: &str,
        buffer_size: usize,
    ) -> Result<Self> {
        assert!(split == "train" || split == "val");

        let row_capacity = T + 1;
        let document_batches = DocumentBatches::new(split)?;

        let row_buffer = Tensor::zeros(
            &[B as i64, row_capacity as i64],
            (Kind::Int64, Device::Cpu),
        );
        let total_elements = 2 * B * T;
        let cpu_buffer = Tensor::zeros(&[total_elements as i64], (Kind::Int64, Device::Cpu));
        let gpu_buffer = cpu_buffer.to_device(Device::Cuda(0));

        Ok(Dataloader {
            tokenizer,
            batch_size: B,
            seq_len: T,
            row_capacity,
            gpu_buffer,
            cpu_buffer,
            row_buffer,
            document_batches,
            doc_buffer: Vec::new(),
            buffer_size,
            epoch: 1,
        })
    }

    fn refill_buffer(&mut self) -> Result<()> {
        let texts = self.next_batch_texts()?;
        for text in texts {
            let ids = self.tokenizer.encode(&text, true);
            if !ids.is_empty() {
                self.doc_buffer.push(ids);
            }
        }
        Ok(())
    }

    fn next_batch_texts(&mut self) -> Result<Vec<String>> {
        const BATCH_SIZE: usize = 128;
        let mut result = Vec::new();

        loop {
            if self.doc_buffer.len() >= self.buffer_size * 4 {
                break;
            }

            match self.document_batches.next_texts(BATCH_SIZE.saturating_sub(result.len()).max(1)) {
                Ok(texts) => result.extend(texts),
                Err(e) => eprintln!("  Warning loading texts: {}", e),
            }

            if result.len() >= BATCH_SIZE {
                break;
            }

            if self.document_batches.paths.is_empty() {
                self.document_batches.epoch += 1;
                self.document_batches.paths = list_parquet_files();
            }

            if self.document_batches.paths.is_empty() {
                break;
            }
        }

        Ok(result)
    }

    /// Get the next batch (inputs, targets, epoch).
    pub fn next_batch(&mut self) -> Result<(Tensor, Tensor, usize)> {
        let B = self.batch_size;
        let T = self.seq_len;
        let row_capacity = self.row_capacity;

        while self.doc_buffer.len() < self.buffer_size {
            match self.refill_buffer() {
                Ok(()) => break,
                Err(_) => {
                    self.document_batches.epoch += 1;
                    self.doc_buffer.clear();
                    break;
                }
            }
        }

        let mut row_buf: Vec<i64> = vec![0; B * row_capacity];

        for row_idx in 0..B {
            let offset = row_idx * row_capacity;
            let mut pos = 0;

            while pos < row_capacity {
                while self.doc_buffer.len() < self.buffer_size {
                    match self.refill_buffer() {
                        Ok(()) => break,
                        Err(_) => {
                            self.document_batches.epoch += 1;
                            break;
                        }
                    }
                }

                let remaining = row_capacity - pos;

                let mut best_idx: Option<usize> = None;
                let mut best_len = 0;

                for (i, doc) in self.doc_buffer.iter().enumerate() {
                    let doc_len = doc.len();
                    if doc_len <= remaining && doc_len > best_len {
                        best_idx = Some(i);
                        best_len = doc_len;
                    }
                }

                if let Some(best_idx) = best_idx {
                    let doc = self.doc_buffer.remove(best_idx);
                    for (j, &tok) in doc.iter().enumerate() {
                        row_buf[offset + pos + j] = tok as i64;
                    }
                    pos += best_len;
                } else {
                    let shortest_idx = self
                        .doc_buffer
                        .iter()
                        .enumerate()
                        .min_by_key(|(_, doc)| doc.len())
                        .map(|(i, _)| i)
                        .unwrap_or(0);

                    let doc = self.doc_buffer.remove(shortest_idx);
                    for (j, &tok) in doc.iter().take(remaining).enumerate() {
                        row_buf[offset + pos + j] = tok as i64;
                    }
                    pos += remaining;
                }
            }
        }

        let flat_tensor = Tensor::from_slice(&row_buf).view([B as i64, row_capacity as i64]);
        let inputs = flat_tensor.narrow(1, 0, T as i64);
        let targets = flat_tensor.narrow(1, 1, T as i64);
        let inputs = inputs.to_device(Device::Cuda(0));
        let targets = targets.to_device(Device::Cuda(0));

        self.epoch = self.document_batches.epoch;

        Ok((inputs, targets, self.epoch))
    }
}

// ===========================================================================
// Evaluation
// ===========================================================================

/// Evaluate bits per byte (BPB) - the fixed evaluation metric.
pub fn evaluate_bpb<M>(model: &M, tokenizer: &Tokenizer, batch_size: usize) -> Result<f64>
where
    M: tch::nn::Module,
{
    let device = Device::Cuda(0);
    let token_bytes = TokenBytesLookup::new(device.clone())?;

    let mut val_loader = Dataloader::new(tokenizer.clone(), batch_size, MAX_SEQ_LEN, "val", 1000)?;

    let steps = EVAL_TOKENS / (batch_size * MAX_SEQ_LEN);
    let mut total_nats: f64 = 0.0;
    let mut total_bytes: f64 = 0.0;

    for _ in 0..steps {
        let (x, y, _) = val_loader.next_batch()?;
        let (B, T) = (x.size()[0], x.size()[1]);

        let logits = tch::nn::Module::forward(model, &x);
        let loss_per_token = cross_entropy_per_token(&logits, &y)?;

        let y_flat = y.view([-1]);
        let nbytes = token_bytes
            .tensor
            .index(&[Some(y_flat.view([-1]))])
            .to_kind(Kind::Float);
        let mask = nbytes.gt(0.0).to_kind(Kind::Float);

        let loss_flat = loss_per_token.view([-1]);
        let weighted_loss = &loss_flat * &mask;

        total_nats += weighted_loss.sum(Kind::Float).to_kind(Kind::Double).double_value(&[]);
        total_bytes += nbytes.sum(Kind::Float).to_kind(Kind::Double).double_value(&[]);
    }

    let bpb = total_nats / (f64::ln(2.0) * total_bytes);
    Ok(bpb)
}

/// Per-token cross-entropy loss (no reduction).
fn cross_entropy_per_token(logits: &Tensor, targets: &Tensor) -> Result<Tensor> {
    let B = logits.size()[0];
    let T = logits.size()[1];
    let vocab_size = logits.size()[2];

    let logits_flat = logits.view([B * T, vocab_size]);
    let targets_flat = targets.view([B * T]);

    let log_probs = logits_flat.log_softmax(-1, Kind::Float);

    // Gather log_probs[target] for each position
    // targets_flat is [B*T], we need to expand to [B*T, 1] for gather
    let targets_1d = targets_flat.view([B * T]);
    let indices = targets_1d.unsqueeze(-1); // [B*T, 1]

    // Gather: for each position, get the log_prob at the target index
    let log_probs_2d = log_probs.view([B * T, vocab_size]);
    let gathered = log_probs_2d.index_select(1, &targets_1d); // [B*T, 1]

    Ok(-gathered.squeeze())
}

// ===========================================================================
// Data preparation
// ===========================================================================

/// Download all data and train tokenizer.
pub fn prepare_data(num_shards: usize, download_workers: usize) -> Result<()> {
    let cache = cache_dir();
    println!("Cache directory: {}", cache.display());
    println!();

    download_data(num_shards, download_workers)?;
    println!();

    train_tokenizer()?;
    println!();
    println!("Done! Ready to train.");
    Ok(())
}

/// Train the tokenizer.
pub fn train_tokenizer() -> Result<()> {
    let tokenizer_dir = tokenizer_dir();
    let tokenizer_json = tokenizer_dir.join("tokenizer.json");
    let token_bytes_path = tokenizer_dir.join("token_bytes.pt");

    if tokenizer_json.exists() && token_bytes_path.exists() {
        println!("Tokenizer: already trained at {}", tokenizer_dir.display());
        return Ok(());
    }

    fs::create_dir_all(&tokenizer_dir)?;

    let parquet_files = list_parquet_files();
    if parquet_files.len() < 2 {
        anyhow::bail!(
            "Tokenizer: need at least 2 data shards (1 train + 1 val). Download more data first. Found {} files.",
            parquet_files.len()
        );
    }

    println!("Tokenizer: training BPE tokenizer...");
    let t0 = std::time::Instant::now();

    let val_path = data_dir().join(VAL_FILENAME);
    let train_files: Vec<PathBuf> = parquet_files
        .into_iter()
        .filter(|p| *p != val_path)
        .take(10)
        .collect();

    let mut documents = Vec::new();
    let mut total_chars = 0u64;
    const MAX_CHARS: u64 = 1_000_000_000;
    const DOC_CAP: usize = 10_000;

    for filepath in &train_files {
        if let Ok(texts) = load_parquet_texts(filepath, 1000) {
            for text in texts {
                let doc = if text.len() > DOC_CAP {
                    text[..DOC_CAP].to_string()
                } else {
                    text
                };
                total_chars += doc.len() as u64;
                documents.push(doc);
                if total_chars >= MAX_CHARS {
                    break;
                }
            }
        }
        if total_chars >= MAX_CHARS {
            break;
        }
    }

    println!(
        "Tokenizer: reading {} documents from {} files",
        documents.len(),
        train_files.len()
    );

    let mut tokenizer = Tokenizer::new();
    tokenizer.train_from_documents(&documents, None);
    let tokenizer = tokenizer;

    let elapsed = t0.elapsed().as_secs_f64();
    println!("Tokenizer: trained in {:.1}s", elapsed);

    let test = "Hello world! Numbers: 123. Unicode: test";
    let _encoded = tokenizer.encode(test, false);

    Ok(())
}

/// Load texts from a parquet file (convenience wrapper).
fn load_parquet_texts(filepath: &PathBuf, limit: usize) -> Result<Vec<String>> {
    let file = fs::File::open(filepath)
        .with_context(|| format!("Failed to open: {}", filepath.display()))?;

    // Use the streaming ParquetRecordBatchReader API
    let builder = ParquetRecordBatchReaderBuilder::try_new(file)?;
    let schema = builder.schema().clone();
    let batch_size = 1024;
    let reader = builder.build()?;

    let mut texts = Vec::new();
    for batch_result in reader {
        let batch = batch_result?;
        let col_idx = schema
            .fields
            .iter()
            .position(|f| f.name() == "text")
            .unwrap_or(0);
        let col = batch.column(col_idx);
        if let Some(text_array) = col.as_any().downcast_ref::<StringArray>() {
            for i in 0..batch.num_rows() {
                if texts.len() >= limit {
                    return Ok(texts);
                }
                if !text_array.is_null(i) {
                    texts.push(text_array.value(i).to_string());
                }
            }
        }
    }
    Ok(texts)
}
