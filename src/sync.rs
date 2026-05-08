// sync.rs — Obsidian logging for autoresearch experiments
// Port of sync_to_obsidian.py / sync workflow

use anyhow::{Context, Result};
use chrono::Local;
use std::fs;
use std::path::PathBuf;

/// Sync an experiment's summary to the Obsidian vault
pub fn sync_to_obsidian(
    experiment_name: &str,
    val_bpb: f64,
    memory_gb: f64,
    mfu_percent: f64,
    total_tokens_m: f64,
    num_steps: i64,
    training_seconds: f64,
    _total_seconds: f64,
    peak_vram_mb: f64,
    startup_time: f64,
    hypothesis: &str,
    diff_summary: &str,
    parent_experiment: Option<&str>,
) -> Result<PathBuf> {
    let vault_dir = PathBuf::from("/home/mctouch/vaults/hermes-agent");
    let experiments_dir = vault_dir.join("Projects/Autoresearch/experiments");
    
    // Ensure directories exist
    fs::create_dir_all(&experiments_dir)
        .with_context(|| "Failed to create experiments directory")?;
    
    // Generate filename from date
    let now = Local::now();
    let date_str = now.format("%Y-%m-%d");
    let time_str = now.format("%H%M");
    let filename = format!("{}-{}-{}.md", date_str, time_str, experiment_name);
    let note_path = experiments_dir.join(&filename);
    
    // Generate git short hash if available
    let git_hash = std::process::Command::new("git")
        .args(["rev-parse", "--short", "HEAD"])
        .output()
        .ok()
        .and_then(|o| String::from_utf8(o.stdout).ok())
        .map(|s| s.trim().to_string())
        .unwrap_or_else(|| "unknown".to_string());
    
    // Build parent experiment link
    let parent_link = match parent_experiment {
        Some(parent) => format!("parent_experiment: \"[[{}]]\"", parent),
        None => "parent_experiment: null".to_string(),
    };
    
    // Build tags
    let tags = build_tags(experiment_name, hypothesis);
    
    // Create the note content
    let content = format!(
        r#"---
title: {}
date: {}
updated: {}
experiment_id: {}
val_bpb: {:.6}
memory_gb: {:.1}
status: pending
branch: autoresearch/manual
{}
type: experiment
tags: [{}]
---

# {}

## Hypothesis

{}

## Diff Summary

{}

## Results

| Metric | Value |
|--------|-------|
| val_bpb | {:.6} |
| memory_gb | {:.1} |
| mfu_percent | {:.2} |
| total_tokens_M | {:.1} |
| num_steps | {} |
| training_seconds | {:.1} |
| peak_vram_mb | {:.1} |
| startup_time | {:.1} |

## Conclusion

pending

## Next Steps

todo

## Links

- [[Autoresearch Index]]
"#,
        experiment_name,
        date_str,
        date_str,
        git_hash,
        val_bpb,
        memory_gb,
        parent_link,
        tags,
        experiment_name,
        hypothesis,
        diff_summary,
        val_bpb,
        memory_gb,
        mfu_percent,
        total_tokens_m,
        num_steps,
        training_seconds,
        peak_vram_mb,
        startup_time,
    );
    
    fs::write(&note_path, content)
        .with_context(|| format!("Failed to write experiment note: {}", note_path.display()))?;
    
    // Update index
    update_index(&vault_dir).ok();
    
    println!("Obsidian: logged experiment to {}", note_path.display());
    Ok(note_path)
}

/// Build tags from experiment name and hypothesis keywords
fn build_tags(name: &str, hypothesis: &str) -> String {
    let text = format!("{} {}", name, hypothesis).to_lowercase();
    let mut tags = vec!["experiment".to_string()];
    
    let keywords: Vec<(&str, &str)> = vec![
        ("lr", "lr-tuning"),
        ("batch", "batch-size"),
        ("architecture", "architecture"),
        ("optimizer", "optimizer"),
        ("muon", "optimizer"),
        ("adam", "optimizer"),
        ("depth", "architecture"),
        ("dim", "architecture"),
        ("window", "attention"),
        ("attention", "attention"),
        ("rope", "position-encoding"),
        ("embedding", "embedding"),
        ("loss", "loss"),
        ("bpb", "metric"),
        ("warmup", "scheduling"),
        ("warmdown", "scheduling"),
        ("decay", "scheduling"),
        ("momentum", "optimizer"),
    ];
    
    for (keyword, tag) in keywords {
        if text.contains(keyword) && !tags.contains(&tag.to_string()) {
            tags.push(tag.to_string());
        }
    }
    
    tags.join(", ")
}

/// Update the Autoresearch Index.md in the vault
fn update_index(vault_dir: &PathBuf) -> Result<()> {
    let index_path = vault_dir.join("Projects/Autoresearch/Autoresearch Index.md");
    
    // List recent experiment notes
    let experiments_dir = vault_dir.join("Projects/Autoresearch/experiments");
    let mut notes: Vec<(String, String)> = Vec::new();
    
    if let Ok(entries) = fs::read_dir(&experiments_dir) {
        let mut file_entries: Vec<_> = entries
            .filter_map(|e| e.ok())
            .filter(|e| {
                e.path()
                    .extension()
                    .map(|ext| ext == "md")
                    .unwrap_or(false)
            })
            .collect();
        
        // Sort by modification time, most recent first
        file_entries.sort_by(|a, b| {
            b.metadata()
                .and_then(|m| m.modified())
                .ok()
                .cmp(&a.metadata().and_then(|m| m.modified()).ok())
        });
        
        for entry in file_entries.iter().take(20) {
            if let Some(name) = entry.file_name().to_str() {
                notes.push((
                    name.to_string(),
                    entry.metadata()
                        .and_then(|m| m.modified())
                        .ok()
                        .map(|t| {
                            t.duration_since(std::time::UNIX_EPOCH)
                                .ok()
                                .map(|d| format!("{}s ago", d.as_secs()))
                                .unwrap_or_else(|| "unknown".to_string())
                        })
                        .unwrap_or_else(|| "unknown".to_string()),
                ));
            }
        }
    }
    
    // Create or update index
    let mut content = format!(
        r#"---
title: Autoresearch Index
type: index
tags: [index, autoresearch]
---

# Autoresearch Experiments

## Active Branches

- `autoresearch/manual` — manual experiments

## Quick Stats

| Metric | Value |
|--------|-------|
| Experiments Run | {} |
| Best val_bpb | TBD |
| Status | Active |

## Recent Experiments

| File | Age |
|------|-----|
"#,
        notes.len()
    );
    
    for (name, age) in &notes {
        let short_name = name.trim_end_matches(".md");
        content.push_str(&format!(
            "- [{}]({}) — {}\n",
            short_name,
            name,
            age
        ));
    }
    
    // Append existing content if file exists
    if index_path.exists() {
        if let Ok(existing) = fs::read_to_string(&index_path) {
            // Extract body (after first ---)
            if let Some(body_start) = existing.find("---") {
                if let Some(end) = existing[body_start + 3..].find("---") {
                    let body = &existing[body_start + 3 + end + 3..];
                    content.push_str(&body);
                } else {
                    content.push_str("\n");
                    content.push_str(&existing[body_start + 3..]);
                }
            }
        }
    }
    
    fs::write(&index_path, content)
        .with_context(|| "Failed to write index")?;
    
    Ok(())
}

/// Create the baseline note
pub fn create_baseline_note(
    val_bpb: f64,
    memory_gb: f64,
    mfu_percent: f64,
    total_tokens_m: f64,
    num_steps: i64,
    peak_vram_mb: f64,
    training_seconds: f64,
) -> Result<PathBuf> {
    let vault_dir = PathBuf::from("/home/mctouch/vaults/hermes-agent");
    let baselines_dir = vault_dir.join("Projects/Autoresearch/baselines");
    
    fs::create_dir_all(&baselines_dir)
        .with_context(|| "Failed to create baselines directory")?;
    
    let now = Local::now();
    let date_str = now.format("%Y-%m-%d");
    let filename = format!("Baseline {}.md", date_str);
    let note_path = baselines_dir.join(&filename);
    
    if note_path.exists() {
        println!("Baseline already exists at {}", note_path.display());
        return Ok(note_path);
    }
    
    let content = format!(
        r#"---
title: Baseline {}
date: {}
updated: {}
val_bpb: {:.6}
memory_gb: {:.1}
mfu_percent: {:.2}
total_tokens_M: {:.1}
num_steps: {}
peak_vram_mb: {:.1}
training_seconds: {:.1}
status: baseline
branch: main
type: summary
tags: [baseline, training, model]
---

# Baseline {}

This is the baseline experiment from the original autoresearch project.

## Configuration

- **val_bpb**: {:.6}
- **peak_vram_mb**: {:.1}
- **mfu_percent**: {:.2}
- **total_tokens_M**: {:.1}
- **training_seconds**: {:.1}

## Links

- [[Autoresearch Index]]
"#,
        date_str,
        date_str,
        date_str,
        val_bpb,
        memory_gb,
        mfu_percent,
        total_tokens_m,
        num_steps,
        peak_vram_mb,
        training_seconds,
        date_str,
        val_bpb,
        peak_vram_mb,
        mfu_percent,
        total_tokens_m,
        training_seconds,
    );
    
    fs::write(&note_path, content)
        .with_context(|| format!("Failed to write baseline note: {}", note_path.display()))?;
    
    println!("Baseline: created {}", note_path.display());
    Ok(note_path)
}
