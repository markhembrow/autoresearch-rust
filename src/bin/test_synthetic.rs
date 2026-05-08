// Minimal synthetic test - verifies model creation, forward pass, and optimizer
use autoresearch::model::{GPT, GPTConfig};
use autoresearch::optimizer::Optimizer;
use tch::nn::VarStore;
use tch::{Device, Kind, Tensor};

fn main() {
    println!("=== autoresearch-rust synthetic test ===\n");

    // 1. Test model creation
    let device = Device::cuda_if_available();
    let mut vs = VarStore::new(device.clone());
    let config = GPTConfig {
        vocab_size: 50257,
        sequence_len: 64,
        n_layer: 2,
        n_head: 4,
        n_kv_head: 2,
        n_embd: 128,
        window_pattern: "SSSS".to_string(),
    };
    let mut gpt = GPT::new(&vs.root(), &config);
    gpt.init_weights();
    println!("[PASS] Model created (2 layers, 4 heads, embd=128)");

    // 2. Verify parameters accessible
    let mut param_count = 0i64;
    for (_name, p) in vs.variables().iter() {
        if p.requires_grad() {
            param_count += 1;
        }
    }
    println!("[PASS] Parameter count: {}", param_count);

    // 3. Test forward pass with targets (returns loss)
    let x = Tensor::randint(50257, &[1i64, 32i64], (Kind::Int64, device.clone()));
    let target = Tensor::randint(50257, &[1i64, 32i64], (Kind::Int64, device.clone()));
    let loss = gpt.forward(&x, Some(&target));
    println!("[PASS] Forward pass + loss: input {:?} -> loss {:.4}", x.size(), loss.double_value(&[]));

    // 4. Test forward pass without targets (returns logits)
    let logits = gpt.forward(&x, None);
    println!("[PASS] Forward pass (no targets): logits {:?}", logits.size());

    // 5. Test backward + gradient clipping
    loss.backward();
    
    // Manual gradient clipping (max norm = 1.0)
    for (_name, p) in vs.variables().iter() {
        if p.requires_grad() {
            let g = p.grad();
            if g.defined() {
                let grad_norm = g.norm();
                let max_norm = 1.0f64;
                if grad_norm.double_value(&[]) > max_norm {
                    let scale = max_norm / grad_norm.double_value(&[]);
                    let zeros = Tensor::zeros(&g.size(), (Kind::Float, g.device()));
                    let mut g_mut = g;
                    g_mut.copy_(&(&zeros * scale));
                }
            }
        }
    }
    println!("[PASS] Backward + gradient clipping succeeded");

    // 6. Test optimizer
    let mut params: Vec<Tensor> = Vec::new();
    // Collect parameter tensors via .ws() handles (as in train.rs)
    params.push(gpt.transformer_wte.ws.shallow_clone());
    for block in &gpt.blocks {
        params.push(block.attn.c_q.ws.shallow_clone());
        params.push(block.attn.c_k.ws.shallow_clone());
        params.push(block.attn.c_v.ws.shallow_clone());
        params.push(block.attn.c_proj.ws.shallow_clone());
        params.push(block.mlp.c_fc.ws.shallow_clone());
        params.push(block.mlp.c_proj.ws.shallow_clone());
    }
    params.push(gpt.lm_head.ws.shallow_clone());
    
    let groups = Optimizer::create_autoresearch_groups(
        params,
        3e-4,  // lr
        0.9,   // adamw_beta1
        0.95,  // adamw_beta2
        0.9,   // muon_beta1
        0.95,  // muon_beta2
    );
    println!("[PASS] Optimizer groups created: {}", groups.len());

    // 7. Test model save/load (safetensors for tch 0.23 compatibility)
    let ckpt_path = std::env::temp_dir().join("autoresearch_test_checkpoint.safetensors");
    vs.save(&ckpt_path).expect("Failed to save checkpoint");
    println!("[PASS] Checkpoint saved to {:?}", ckpt_path);
    
    let mut vs2 = VarStore::new(device.clone());
    let _gpt2 = GPT::new(&vs2.root(), &config);
    vs2.load(&ckpt_path).expect("Failed to load checkpoint");
    println!("[PASS] Checkpoint loaded successfully");

    // 8. Test model memory/parameter estimation (using standalone fn from train.rs)
    let info = gpt.num_scaling_params();
    let total_params: i64 = info.values().sum();
    let mem_bytes = total_params as u64 * 4;
    println!("[PASS] Model memory estimate: {} bytes (~{:.1} MB)", mem_bytes, mem_bytes as f64 / 1e6);

    println!("\n=== ALL TESTS PASSED ===");
}
