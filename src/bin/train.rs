// train.rs — Core training loop for autoresearch
// Port of train.py main training loop
//
// Orchestrates: model init, optimizer, dataloader, time-budgeted training
// with LR scheduling, validation, MFU tracking, and Obsidian sync.

use anyhow::{Context, Result};
use autoresearch::data::{Dataloader, Tokenizer};
use autoresearch::model::{GPT, GPTConfig};
use autoresearch::optimizer::Optimizer;
use autoresearch::sync::sync_to_obsidian;
use autoresearch::util::{
    EMA, human_bytes, human_time, progress_line, print_summary, TrainingProgress,
};
use autoresearch::{
    BASE_URL, EVAL_TOKENS, H100_BF16_PEAK_FLOPS, MAX_SEQ_LEN, MAX_SHARD, NUM_SPECIAL_TOKENS,
    SPECIAL_TOKENS, TIME_BUDGET, VOCAB_SIZE, VAL_FILENAME, VAL_SHARD,
};
use chrono::Local;
use clap::Parser;
use std::fs;
use std::io::Write;
use std::path::PathBuf;
use std::time::Instant;
use tch::nn::VarStore;
use tch::{Device, Kind, Tensor};

// ---------------------------------------------------------------------------
// CLI arguments
// ---------------------------------------------------------------------------
#[derive(Parser, Debug)]
#[command(name = "train", about = "Train a GPT model with autoresearch")]
struct Args {
    /// Number of training shards to download (default: all)
    #[arg(short, long, default_value_t = 0)]
    num_shards: usize,

    /// Learning rate
    #[arg(short = 'r', long, default_value_t = 3e-4)]
    lr: f64,

    /// Batch size
    #[arg(short, long, default_value_t = 32)]
    batch_size: usize,

    /// Sequence length
    #[arg(short, long, default_value_t = 512)]
    seq_len: usize,

    /// Number of layers
    #[arg(short = 'l', long, default_value_t = 6)]
    n_layer: usize,

    /// Number of heads
    #[arg(short = 'a', long, default_value_t = 6)]
    n_head: usize,

    /// Number of KV heads
    #[arg(long, default_value_t = 2)]
    n_kv_head: usize,

    /// Embedding dimension
    #[arg(short = 'e', long, default_value_t = 288)]
    n_embd: usize,

    /// Window pattern (e.g. "LSSS" — L=long, S=short)
    #[arg(long, default_value = "LSSS")]
    window_pattern: String,

    /// Number of validation steps
    #[arg(long, default_value_t = 8)]
    val_steps: usize,

    /// How often to run validation (in steps)
    #[arg(long, default_value_t = 50)]
    val_every: usize,

    /// Model checkpoint save path
    #[arg(long)]
    ckpt_path: Option<PathBuf>,

    /// Model checkpoint to resume from
    #[arg(long)]
    resume: Option<PathBuf>,

    /// Hypothesis for experiment logging
    #[arg(long, default_value = "")]
    hypothesis: String,

    /// Diff summary for experiment logging
    #[arg(long, default_value = "")]
    diff_summary: String,

    /// Number of data loading workers
    #[arg(long, default_value_t = 4)]
    workers: usize,

    /// Buffer size for document packing (number of docs)
    #[arg(long, default_value_t = 2048)]
    buffer_size: usize,
}

// ---------------------------------------------------------------------------
// LR scheduling — matches util.rs TrainingProgress::lr_multiplier
// ---------------------------------------------------------------------------
fn lr_schedule(progress: f64, warmup_ratio: f64, warmdown_ratio: f64, final_lr_frac: f64) -> f64 {
    TrainingProgress::lr_multiplier(progress, warmup_ratio, warmdown_ratio, final_lr_frac)
}

/// Muon momentum ramp — matches util.rs TrainingProgress::muon_momentum
fn muon_momentum_ramp(step: i64) -> f64 {
    TrainingProgress::muon_momentum(step)
}

/// Compute MFU (Model FLOPs Utilization)
fn compute_mfu(flops_per_step: f64, dt_s: f64, peak_flops: f64) -> f64 {
    if dt_s <= 0.0 || peak_flops <= 0.0 {
        return 0.0;
    }
    (flops_per_step / dt_s) / peak_flops * 100.0
}

/// Convert per-token cross-entropy nats to bits per byte
fn nats_to_bpb(nats: f64) -> f64 {
    nats / std::f64::consts::LN_2
}

// ---------------------------------------------------------------------------
// Evaluate validation loss
// ---------------------------------------------------------------------------
fn evaluate_loss(
    model: &GPT,
    val_loader: &mut Dataloader,
    val_steps: usize,
) -> f64 {
    let mut total_loss = 0.0;
    let mut count = 0usize;

    for _ in 0..val_steps {
        match val_loader.next_batch() {
            Ok((x, y, _)) => {
                let loss = model.forward(&x, Some(&y));
                total_loss += loss.double_value(&[]) as f64;
                count += 1;
            }
            Err(_) => break,
        }
    }

    if count > 0 {
        total_loss / count as f64
    } else {
        f64::MAX
    }
}

/// Estimate memory footprint of the model in bytes
fn estimate_model_memory_bytes(model: &GPT, config: &GPTConfig) -> u64 {
    // Parameter count * 4 bytes (float32)
    let info = model.num_scaling_params();
    let total_params: i64 = info.values().sum();
    (total_params as u64) * 4
}

// ---------------------------------------------------------------------------
// Main
// ---------------------------------------------------------------------------
fn main() -> Result<()> {
    let args = Args::parse();

    println!("=== autoresearch-rust: Training ===");
    println!();

    // Record wall-clock start
    let wall_start = Instant::now();

    // ---------------------------------------------------------------------------
    // 1. Set up device
    // ---------------------------------------------------------------------------
    println!("1. Setting up device...");
    let device = Device::cuda_if_available();
    if device.is_cuda() {
        println!("   Using CUDA");
    } else {
        println!("   WARNING: CUDA not available, using CPU (very slow!)");
    }

    // ---------------------------------------------------------------------------
    // 2. Prepare model config
    // ---------------------------------------------------------------------------
    println!("\n2. Initializing model config...");
    let config = GPTConfig {
        sequence_len: args.seq_len,
        vocab_size: VOCAB_SIZE,
        n_layer: args.n_layer,
        n_head: args.n_head,
        n_kv_head: args.n_kv_head,
        n_embd: args.n_embd,
        window_pattern: args.window_pattern.clone(),
    };
    println!(
        "   n_layer={}, n_head={}, n_kv_head={}, n_embd={}, seq_len={}, window={}",
        args.n_layer, args.n_head, args.n_kv_head, args.n_embd, args.seq_len, args.window_pattern
    );

    // ---------------------------------------------------------------------------
    // 3. Download data if needed
    // ---------------------------------------------------------------------------
    println!("\n3. Checking data...");
    let data_dir = autoresearch::data_dir();
    if !data_dir.exists() || autoresearch::data::list_parquet_files().is_empty() {
        println!("   No data found, downloading...");
        let num_to_download = if args.num_shards > 0 {
            args.num_shards
        } else {
            MAX_SHARD
        };
        autoresearch::data::download_data(num_to_download, args.workers)?;
    } else {
        let files = autoresearch::data::list_parquet_files();
        println!(
            "   Found {} data files at {}",
            files.len(),
            data_dir.display()
        );
    }

    // ---------------------------------------------------------------------------
    // 4. Train/load tokenizer
    // ---------------------------------------------------------------------------
    println!("\n4. Preparing tokenizer...");
    let tokenizer_dir = autoresearch::tokenizer_dir();
    if !tokenizer_dir.join("tokenizer.bin").exists() {
        println!("   Training tokenizer from data...");
        autoresearch::data::train_tokenizer()?;
    }

    let tokenizer = Tokenizer::from_directory().context("Failed to load tokenizer")?;
    println!(
        "   Tokenizer loaded, vocab_size={}",
        tokenizer.get_vocab_size()
    );

    // Ensure val shard exists
    let val_path = data_dir.join(VAL_FILENAME);
    if !val_path.exists() {
        println!("   Downloading validation shard...");
        autoresearch::data::download_single_shard(VAL_SHARD)?;
    }

    // ---------------------------------------------------------------------------
    // 5. Build model + optimizer
    // ---------------------------------------------------------------------------
    println!("\n5. Building model and optimizer...");
    let mut vs = VarStore::new(device.clone());
    vs.set_device(device.clone());

    let mut model = GPT::new(&vs.root(), &config);
    model.init_weights();

    // Extract all trainable parameter tensors from the VarStore.
    // tch-rs VarStore gives us handles via nn::Path.
    let mut param_tensors: Vec<Tensor> = Vec::new();

    // We build a parallel structure to track param dimensions for optimizer grouping.
    // Since optimizer.rs expects Vec<Tensor> (the ws() handles), we collect them.
    // The GPT struct exposes the nn::Path via the model, but we need actual
    // mutable tensor references for optimizer updates.
    //
    // In tch-rs, nn::Path.ws returns a Tensor that refers to the trainable
    // weights in the VarStore. Cloning it gives us a handle we can pass to
    // the optimizer.

    // Transformer embedding
    param_tensors.push(model.transformer_wte.ws.shallow_clone());

    // Blocks
    for block in &model.blocks {
        // Attention: c_q, c_k, c_v, c_proj
        param_tensors.push(block.attn.c_q.ws.shallow_clone());
        param_tensors.push(block.attn.c_k.ws.shallow_clone());
        param_tensors.push(block.attn.c_v.ws.shallow_clone());
        param_tensors.push(block.attn.c_proj.ws.shallow_clone());

        // Value embedding gate (if present)
        if let Some(ve_gate) = &block.attn.ve_gate {
            param_tensors.push(ve_gate.ws.shallow_clone());
        }

        // MLP: c_fc, c_proj
        param_tensors.push(block.mlp.c_fc.ws.shallow_clone());
        param_tensors.push(block.mlp.c_proj.ws.shallow_clone());
    }

    // LM head
    param_tensors.push(model.lm_head.ws.shallow_clone());

    // Scalar params: resid_lambdas, x0_lambdas
    param_tensors.push(model.resid_lambdas.shallow_clone());
    param_tensors.push(model.x0_lambdas.shallow_clone());

    // Value embeddings
    for ve in model.value_embeds.values() {
        param_tensors.push(ve.ws.shallow_clone());
    }

    // Create optimizer groups: 2D+ params -> Muon, 1D/0D -> AdamW
    let groups = Optimizer::create_autoresearch_groups(
        param_tensors,
        args.lr,
        0.9, // adamw_beta1
        0.95, // adamw_beta2
        0.9,  // muon_beta1
        0.95, // muon_beta2
    );
    let mut optimizer = Optimizer::new(groups);

    // Print model info
    let param_info = model.num_scaling_params();
    let total_params: i64 = param_info.values().sum();
    let total_params_m = total_params as f64 / 1_000_000.0;
    println!("   Parameters: {:.1}M", total_params_m);
    for (k, v) in &param_info {
        println!("     {:18}: {:10} ({:.2}M)", k, v, *v as f64 / 1e6);
    }

    let flops = model.estimate_flops();
    println!("   Estimated FLOPs/token (fwd+bwd): {:.2}B", flops / 1e9);

    // Model memory estimate
    let model_mem_bytes = estimate_model_memory_bytes(&model, &config);
    println!(
        "   Model memory (fp32): {}",
        human_bytes(model_mem_bytes as u64)
    );

    // ---------------------------------------------------------------------------
    // 6. Load data
    // ---------------------------------------------------------------------------
    println!("\n6. Loading data...");
    let mut train_loader = Dataloader::new(
        tokenizer.clone(),
        args.batch_size,
        args.seq_len,
        "train",
        args.buffer_size,
    )?;
    let mut val_loader = Dataloader::new(
        tokenizer.clone(),
        4, // smaller batch for val
        args.seq_len,
        "val",
        512,
    )?;
    println!(
        "   Train: batch_size={}, seq_len={}",
        args.batch_size, args.seq_len
    );
    println!("   Val:   batch_size=4, seq_len={}", args.seq_len);

    // ---------------------------------------------------------------------------
    // 7. Training loop
    // ---------------------------------------------------------------------------
    println!("\n7. Starting training (budget: {:.0}s)...", TIME_BUDGET);
    println!();

    let training_start = Instant::now();
    let mut loss_ema = EMA::new(0.9);
    let mut total_tokens = 0i64;
    let mut num_steps = 0i64;
    let mut best_val_bpb = f64::MAX;
    let mut steady_state_mfu = 0.0;
    let mut mfu_window: Vec<f64> = Vec::new();

    // Skip first 10% of steps for warmup MFU estimation
    // Rough estimate: 2s per step, so 300s / 2s * 0.10 = 15
    let estimated_total_steps = (TIME_BUDGET / 2.0) as i64;
    let steady_start = estimated_total_steps.max(10) * 10 / 100; // 10%

    // LR schedule parameters (matching Python reference)
    let warmup_ratio = 0.1;
    let warmdown_ratio = 0.1;
    let final_lr_frac = 0.1;

    // Column headers
    println!(
        "   {:>6}  {:>10}  {:>8}  {:>8}  {:>6}  {:>6}",
        "Step", "Loss", "LR", "dt(ms)", "MFU%", "Epoch"
    );
    println!("   {}", "-".repeat(55));

    loop {
        let step_start = Instant::now();

        // Check time budget
        let elapsed = training_start.elapsed().as_secs_f64();
        let progress = elapsed / TIME_BUDGET;

        if progress >= 1.0 {
            println!(
                "\n   Time budget reached ({:.0}s). Training complete.",
                TIME_BUDGET
            );
            break;
        }

        // --- Load batch ---
        let (x, y, epoch) = match train_loader.next_batch() {
            Ok(batch) => batch,
            Err(e) => {
                eprintln!("\n   Error loading batch: {}", e);
                break;
            }
        };

        let (B, T) = (x.size()[0] as i64, x.size()[1] as i64);

        // --- Zero gradients ---
        for (_name, p) in vs.variables().iter() {
            if p.requires_grad() {
                let mut g = p.grad();
                if g.defined() {
                    let zeros = Tensor::zeros_like(&g);
                    g.copy_(&zeros);
                }
            }
        }

        // --- Forward pass ---
        let loss = model.forward(&x, Some(&y));

        // --- Backward pass ---
        loss.backward();

        // --- Gradient clipping (max norm = 1.0) ---
        for (_name, p) in vs.variables().iter() {
            if p.requires_grad() {
                let mut g = p.grad();
                if g.defined() {
                    let grad_norm = g.norm();
                    let max_norm = 1.0f64;
                    if grad_norm.double_value(&[]) > max_norm {
                        let scale = max_norm / grad_norm.double_value(&[]);
                        g.multiply_scalar_(scale);
                    }
                }
            }
        }

        // --- Update learning rate ---
        let lr_mult = lr_schedule(progress, warmup_ratio, warmdown_ratio, final_lr_frac);
        let current_lr = args.lr * lr_mult;

        // --- Update Muon momentum (ramp 0.85 -> 0.95 over 300 steps) ---
        let current_momentum = muon_momentum_ramp(num_steps);

        // Temporarily override group LRs and Muon momentum for this step
        {
            for (gi, g) in optimizer.groups.iter_mut().enumerate() {
                if gi == 0 {
                    // AdamW group
                    g.lr = current_lr;
                } else {
                    // Muon group (typically second group)
                    g.lr = current_lr * 0.01;
                    if let Some(ref mut m) = g.momentum {
                        if num_steps < 300 {
                            *m = current_momentum;
                        }
                    }
                }
            }
        }

        // --- Optimizer step ---
        if let Err(e) = optimizer.step() {
            eprintln!("\n   Optimizer error: {}", e);
            break;
        }

        // --- Collect metrics ---
        let step_end = Instant::now();
        let dt_s = step_start.elapsed().as_secs_f64();
        let dt_ms = dt_s * 1000.0;

        let loss_val = loss.double_value(&[]) as f64;
        loss_ema.update(loss_val);

        num_steps += 1;
        let batch_tokens = (B * T) as i64;
        total_tokens += batch_tokens;

        // MFU
        let mfu = compute_mfu(flops, dt_s, H100_BF16_PEAK_FLOPS);
        if num_steps > steady_start {
            mfu_window.push(mfu);
            if mfu_window.len() > 20 {
                mfu_window.remove(0);
            }
            steady_state_mfu = mfu_window.iter().sum::<f64>() / mfu_window.len() as f64;
        }

        // --- Print per-step progress ---
        let pct = progress * 100.0;
        let remaining = (TIME_BUDGET - elapsed).max(0.0);
        let tok_per_sec = if dt_s > 0.0 {
            (batch_tokens as f64 / dt_s) as i64
        } else {
            0
        };

        print!(
            "{}",
            progress_line(
                num_steps,
                pct,
                loss_val,
                lr_mult,
                dt_ms,
                tok_per_sec,
                mfu,
                epoch as i64,
                remaining,
            )
        );
        std::io::stdout().flush().ok();

        // --- Periodic validation ---
        if num_steps % args.val_every as i64 == 0 || num_steps == 1 {
            print!("\n");

            let val_loss = evaluate_loss(&model, &mut val_loader, args.val_steps);
            let val_bpb = nats_to_bpb(val_loss);

            println!(
                "   Step {:6} | val_loss: {:.4} | val_bpb: {:.6} | best_bpb: {:.6}",
                num_steps, val_loss, val_bpb, best_val_bpb
            );

            // Save best checkpoint
            if val_bpb < best_val_bpb {
                best_val_bpb = val_bpb;
                if let Some(ref ckpt_dir) = args.ckpt_path {
                    let ckpt_file = ckpt_dir.join("best.ckpt");
                    if let Err(e) = vs.save(&ckpt_file) {
                        eprintln!("   Warning: failed to save checkpoint: {}", e);
                    } else {
                        println!("   Saved best checkpoint to {}", ckpt_file.display());
                    }
                }
            }
        }

        // Safety: hard stop at 10x budget
        if elapsed > TIME_BUDGET * 10.0 {
            println!(
                "\n   Hard stop: exceeded 10x time budget ({:.0}s).",
                TIME_BUDGET * 10.0
            );
            break;
        }
    }

    // --- Final validation ---
    print!("\n");
    println!("\nFinal validation...");
    let final_val_loss = evaluate_loss(&model, &mut val_loader, args.val_steps);
    let final_val_bpb = nats_to_bpb(final_val_loss);
    println!(
        "Final val_loss: {:.4} | val_bpb: {:.6}",
        final_val_loss, final_val_bpb
    );
    if final_val_bpb < best_val_bpb {
        best_val_bpb = final_val_bpb;
    }

    // ---------------------------------------------------------------------------
    // 8. Save final checkpoint
    // ---------------------------------------------------------------------------
    if let Some(ref ckpt_dir) = args.ckpt_path {
        fs::create_dir_all(ckpt_dir).ok();
        let ckpt_file = ckpt_dir.join("final.ckpt");
        if let Err(e) = vs.save(&ckpt_file) {
            eprintln!("Warning: failed to save final checkpoint: {}", e);
        } else {
            println!("\nSaved final checkpoint to {}", ckpt_file.display());
        }
    }

    // ---------------------------------------------------------------------------
    // 9. Summary
    // ---------------------------------------------------------------------------
    let training_elapsed = training_start.elapsed().as_secs_f64();
    let wall_elapsed = wall_start.elapsed().as_secs_f64();
    let startup_time = wall_elapsed - training_elapsed;
    let total_tokens_m = total_tokens as f64 / 1_000_000.0;

    // Peak VRAM: estimate from model size + optimizer state
    // AdamW: 2 states per param (exp_avg, exp_avg_sq) = 8 bytes/param
    // Muon: 2 buffers per group = ~8 bytes/param
    let optimizer_mem = model_mem_bytes * 4; // rough: 4x model for optimizer states
    let peak_vram_mb = (model_mem_bytes + optimizer_mem) as f64 / 1024.0 / 1024.0;

    println!();
    println!();
    print_summary(
        final_val_bpb,
        training_elapsed,
        wall_elapsed,
        peak_vram_mb,
        steady_state_mfu,
        total_tokens_m,
        num_steps,
        total_params_m,
        startup_time,
    );

    // ---------------------------------------------------------------------------
    // 10. Sync to Obsidian
    // ---------------------------------------------------------------------------
    println!("\nSyncing to Obsidian...");

    let experiment_name = format!(
        "nl{}nh{}ne{}bs{}sl{}w{}",
        args.n_layer, args.n_head, args.n_embd, args.batch_size, args.seq_len, args.window_pattern
    );

    if let Err(e) = sync_to_obsidian(
        &experiment_name,
        final_val_bpb,
        peak_vram_mb / 1024.0,
        steady_state_mfu,
        total_tokens_m,
        num_steps,
        training_elapsed,
        wall_elapsed,
        peak_vram_mb,
        startup_time,
        &args.hypothesis,
        &args.diff_summary,
        None,
    ) {
        eprintln!("Warning: Obsidian sync failed: {}", e);
    }

    println!("\nDone!");
    Ok(())
}
