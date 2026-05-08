// autoresearch_lib — shared constants, types, and utilities
// Rust port of karpathy/autoresearch

pub mod data;
pub mod model;
pub mod optimizer;
pub mod sync;
pub mod util;

use std::path::PathBuf;

/// Maximum sequence length for the transformer
pub const MAX_SEQ_LEN: usize = 2048;

/// Training time budget in seconds (5 minutes)
pub const TIME_BUDGET: f64 = 300.0;

/// Number of tokens for validation evaluation
pub const EVAL_TOKENS: usize = 524288;

/// Base URL for dataset shards
pub const BASE_URL: &str = "https://huggingface.co/datasets/karpathy/climbmix-400b-shuffle/resolve/main";

/// Maximum shard number
pub const MAX_SHARD: usize = 6542;

/// Validation shard (pinned)
pub const VAL_SHARD: usize = 6542;

/// Validation shard filename
pub const VAL_FILENAME: &str = "shard_06542.parquet";

/// Vocabulary size for tokenizer
pub const VOCAB_SIZE: usize = 8192;

/// BPE split pattern (GPT-4 style)
pub const SPLIT_PATTERN: &str = r"'(?i:[sdmt]|ll|ve|re)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,2}|[^\s\p{L}\p{N}]?+[\r\n]*|\s*[\r\n]|\s+(?!\S)|\s+";

/// Special tokens
pub const SPECIAL_TOKENS: [&str; 4] = ["<|end_of_text|>", "<|padding|>", "<|startoftext|>", "<|finetune_right_pad_id|>"];

/// BOS token
pub const BOS_TOKEN: &str = "<|startoftext|>";

/// Number of special tokens
pub const NUM_SPECIAL_TOKENS: usize = SPECIAL_TOKENS.len();

/// Cache directory
pub fn cache_dir() -> PathBuf {
    let home = home_dir();
    home.join(".cache").join("autoresearch")
}

/// Data directory
pub fn data_dir() -> PathBuf {
    cache_dir().join("data")
}

/// Tokenizer directory
pub fn tokenizer_dir() -> PathBuf {
    cache_dir().join("tokenizer")
}

/// H100 BF16 peak FLOPS
pub const H100_BF16_PEAK_FLOPS: f64 = 989.5e12;

fn home_dir() -> PathBuf {
    std::env::var("HOME")
        .map(PathBuf::from)
        .unwrap_or_else(|_| PathBuf::from("/home/mctouch"))
}
