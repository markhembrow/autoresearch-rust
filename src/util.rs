// util.rs — Utility functions for autoresearch
// Port of util.py (if any), plus general helpers

/// Format bytes to human-readable string
pub fn human_bytes(b: u64) -> String {
    const UNITS: [&str; 5] = ["B", "K", "M", "G", "T"];
    let mut size = b as f64;
    let mut unit_idx = 0;
    while size >= 1024.0 && unit_idx < UNITS.len() - 1 {
        size /= 1024.0;
        unit_idx += 1;
    }
    format!("{:.1} {}", size, UNITS[unit_idx])
}

/// Format elapsed seconds to human-readable string
pub fn human_time(secs: f64) -> String {
    if secs < 60.0 {
        format!("{:.1}s", secs)
    } else if secs < 3600.0 {
        format!("{:.1}m {:.0}s", secs / 60.0, secs % 60.0)
    } else {
        format!("{:.1}h {:.0}m", secs / 3600.0, (secs % 3600.0) / 60.0)
    }
}

/// Format number with commas (manual implementation since Rust doesn't support {:,})
pub fn format_num(n: i64) -> String {
    let abs = n.unsigned_abs();
    let digits: Vec<char> = format!("{}", abs).chars().rev().collect();
    let mut result = Vec::new();
    for (i, &c) in digits.iter().enumerate() {
        if i > 0 && i % 3 == 0 {
            result.push(',');
        }
        result.push(c);
    }
    result.reverse();
    let mut s: String = result.iter().collect();
    if n < 0 {
        s = format!("-{}", s);
    }
    s
}

/// Format number with commas and M/B suffixes for large numbers
pub fn format_num_human(n: i64) -> String {
    let abs = n.unsigned_abs() as u64;
    if abs >= 1_000_000_000_000_000 {
        format!("{:.1}Q", n as f64 / 1e15)
    } else if abs >= 1_000_000_000_000 {
        format!("{:.1}T", n as f64 / 1e12)
    } else if abs >= 1_000_000_000 {
        format!("{:.1}B", n as f64 / 1e9)
    } else if abs >= 1_000_000 {
        format!("{:.1}M", n as f64 / 1e6)
    } else if abs >= 1_000 {
        format_num(n)
    } else {
        format_num(n)
    }
}

/// EMA (Exponential Moving Average) state
#[derive(Debug, Clone)]
pub struct EMA {
    pub beta: f64,
    pub smoothed: f64,
    pub count: i64,
}

impl EMA {
    pub fn new(beta: f64) -> Self {
        EMA {
            beta,
            smoothed: 0.0,
            count: 0,
        }
    }

    pub fn update(&mut self, value: f64) {
        self.smoothed = self.beta * self.smoothed + (1.0 - self.beta) * value;
        self.count += 1;
    }

    /// Get debiased smoothed value (corrects for initial bias)
    pub fn debiased(&self) -> f64 {
        self.smoothed / (1.0 - self.beta.powi(self.count as i32))
    }
}

impl Default for EMA {
    fn default() -> Self {
        EMA::new(0.9)
    }
}

/// Progress tracking for training
#[derive(Debug)]
pub struct TrainingProgress {
    pub total_training_time: f64,
    pub time_budget: f64,
    pub step: i64,
}

impl TrainingProgress {
    /// Returns progress as a fraction [0, 1]
    pub fn fraction(&self) -> f64 {
        (self.total_training_time / self.time_budget).min(1.0)
    }

    /// Returns remaining time
    pub fn remaining(&self) -> f64 {
        (self.time_budget - self.total_training_time).max(0.0)
    }

    /// Learning rate multiplier based on training progress
    pub fn lr_multiplier(
        progress: f64,
        warmup_ratio: f64,
        warmdown_ratio: f64,
        final_lr_frac: f64,
    ) -> f64 {
        if progress < warmup_ratio {
            if warmup_ratio > 0.0 {
                progress / warmup_ratio
            } else {
                1.0
            }
        } else if progress < 1.0 - warmdown_ratio {
            1.0
        } else {
            let cooldown = (1.0 - progress) / warmdown_ratio;
            cooldown * 1.0 + (1.0 - cooldown) * final_lr_frac
        }
    }

    /// Muon momentum based on step count
    /// Starts at 0.85 and linearly ramps to 0.95 over first 300 steps
    pub fn muon_momentum(step: i64) -> f64 {
        let frac = (step as f64 / 300.0).min(1.0);
        (1.0 - frac) * 0.85 + frac * 0.95
    }

    /// Weight decay decay: decays linearly from initial value to 0
    pub fn weight_decay(progress: f64, initial_wd: f64) -> f64 {
        initial_wd * (1.0 - progress)
    }
}

/// Format a string for carriage-return progress logging
pub fn progress_line(
    step: i64,
    pct_done: f64,
    loss: f64,
    lrm: f64,
    dt_ms: f64,
    tok_per_sec: i64,
    mfu: f64,
    epoch: i64,
    remaining: f64,
) -> String {
    format!(
        "\rstep {:05} ({:5.1}%) | loss: {:.6} | lrm: {:.2} | dt: {:.0}ms | tok/sec: {} | mfu: {:.1}% | epoch: {} | remaining: {:.0}s    ",
        step, pct_done, loss, lrm, dt_ms, tok_per_sec, mfu, epoch, remaining
    )
}

/// Print summary footer after training completes
pub fn print_summary(
    val_bpb: f64,
    training_seconds: f64,
    total_seconds: f64,
    peak_vram_mb: f64,
    steady_state_mfu: f64,
    total_tokens_m: f64,
    num_steps: i64,
    num_params_m: f64,
    startup_time: f64,
) {
    println!("---");
    println!("val_bpb:            {:.6}", val_bpb);
    println!("training_seconds:   {:.1}", training_seconds);
    println!("total_seconds:      {:.1}", total_seconds);
    println!("peak_vram_mb:       {:.1}", peak_vram_mb);
    println!("mfu_percent:        {:.2}", steady_state_mfu);
    println!("total_tokens_M:     {:.1}", total_tokens_m);
    println!("num_steps:          {}", num_steps);
    println!("num_params_M:       {:.1}", num_params_m);
    println!("startup_time:       {:.1}", startup_time);
}
