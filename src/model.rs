// model.rs — GPT model: RMSNorm, RoPE, CausalSelfAttention, MLP, Block, GPT
// Updated for tch-rs 0.23 API

#![allow(non_snake_case)]

use tch::{nn, Device, Kind, Tensor};
use tch::IndexOp;
use tch::nn::Module;

// ---------------------------------------------------------------------------
// RMSNorm
// ---------------------------------------------------------------------------
pub fn rms_norm(x: &Tensor) -> Tensor {
    let epsilon = 1e-5f64;
    let sz = x.size();
    let dims = sz.len() as i64;
    let dims_vec = vec![dims - 1];
    let variance = x.square()
        .sum_dim_intlist(&dims_vec, true, Kind::Float); // (B,T,1) with keepdim=true
    let inv_rms = (&variance + epsilon.sqrt()).rsqrt();
    x * &inv_rms
}

// ---------------------------------------------------------------------------
// Value Embedding gating
// ---------------------------------------------------------------------------
pub fn has_ve(layer_idx: usize, n_layer: usize) -> bool {
    layer_idx % 2 == (n_layer - 1) % 2
}

// ---------------------------------------------------------------------------
// Rotary Embedding (RoPE)
// ---------------------------------------------------------------------------
pub fn apply_rotary_emb(x: &Tensor, cos: &Tensor, sin: &Tensor) -> Tensor {
    assert_eq!(x.dim(), 4);
    let head_dim = x.size()[3];
    let d = head_dim / 2;
    let x1 = x.i((.., .., .., ..d as i64));
    let x2 = x.i((.., .., .., d as i64..));
    let cos1 = cos.i((.., ..x.size()[1] as i64, ..));
    let sin1 = sin.i((.., ..x.size()[1] as i64, ..));
    let y1 = &x1 * &cos1 + &x2 * &sin1;
    let y2 = &x1 * &(-&sin1) + &x2 * &cos1;
    Tensor::cat(&[y1, y2], 3)
}

/// Precompute rotary embeddings (cos, sin)
pub fn precompute_rotary_embeddings(seq_len: usize, head_dim: usize, device: &Device) -> (Tensor, Tensor) {
    let base = 10000.0f64;
    let inv_freq: Vec<f32> = (0..head_dim)
        .step_by(2)
        .map(|i| (1.0 / (base.powf(i as f64 / head_dim as f64))) as f32)
        .collect();
    let inv_freq_t = Tensor::from_slice(&inv_freq).to_device(*device);

    let t: Vec<i64> = (0..seq_len as i64).map(|x| x as i64).collect();
    let t_t = Tensor::from_slice(&t).to_device(*device);

    let freqs = t_t.outer(&inv_freq_t); // (seq_len, head_dim/2)
    let cos = freqs.cos();
    let sin = freqs.sin();

    let cos = cos.unsqueeze(0).unsqueeze(2);
    let sin = sin.unsqueeze(0).unsqueeze(2);

    (cos, sin)
}

// ---------------------------------------------------------------------------
// CausalSelfAttention
// ---------------------------------------------------------------------------
pub struct CausalSelfAttention {
    pub n_head: usize,
    pub n_kv_head: usize,
    pub n_embd: usize,
    pub head_dim: usize,
    pub c_q: nn::Linear,
    pub c_k: nn::Linear,
    pub c_v: nn::Linear,
    pub c_proj: nn::Linear,
    pub ve_gate_channels: usize,
    pub ve_gate: Option<nn::Linear>,
}

impl CausalSelfAttention {
    pub fn new(vs: &nn::Path, config: &GPTConfig, layer_idx: usize) -> Self {
        let n_embd = config.n_embd as i64;
        let n_head = config.n_head as i64;
        let n_kv_head = config.n_kv_head as i64;
        let head_dim = n_embd / n_head;

        assert_eq!(n_embd % n_head, 0);
        assert!(n_kv_head <= n_head && n_head % n_kv_head == 0);

        let bias_cfg = nn::LinearConfig { bias: false, ..Default::default() };
        let c_q = nn::linear(vs / "c_q", n_embd, n_head * head_dim, bias_cfg);
        let c_k = nn::linear(vs / "c_k", n_embd, n_kv_head * head_dim, bias_cfg);
        let c_v = nn::linear(vs / "c_v", n_embd, n_kv_head * head_dim, bias_cfg);
        let c_proj = nn::linear(vs / "c_proj", n_embd, n_embd, bias_cfg);

        let ve_gate_channels = 32i64;
        let ve_gate = if has_ve(layer_idx, config.n_layer) {
            Some(nn::linear(vs / "ve_gate", ve_gate_channels, n_kv_head, bias_cfg))
        } else {
            None
        };

        CausalSelfAttention {
            n_head: n_head as usize,
            n_kv_head: n_kv_head as usize,
            n_embd: n_embd as usize,
            head_dim: head_dim as usize,
            c_q, c_k, c_v, c_proj,
            ve_gate_channels: ve_gate_channels as usize,
            ve_gate,
        }
    }

    pub fn forward(
        &self,
        x: &Tensor,
        ve: Option<&Tensor>,
        cos_sin: (&Tensor, &Tensor),
        window_size: (i64, i64),
    ) -> Tensor {
        let (B, T, _C) = (x.size()[0], x.size()[1], x.size()[2]);

        let q = self.c_q.forward(x).view([B, T, self.n_head as i64, self.head_dim as i64]);
        let k = self.c_k.forward(x).view([B, T, self.n_kv_head as i64, self.head_dim as i64]);
        let v = self.c_v.forward(x).view([B, T, self.n_kv_head as i64, self.head_dim as i64]);

        // Value residual (ResFormer)
        let v = if let Some(ve_t) = ve {
            let ve_t = ve_t.view([B, T, self.n_kv_head as i64, self.head_dim as i64]);
            let gate = 2.0f64
                * &self.ve_gate.as_ref().unwrap().forward(&x.i((.., .., ..self.ve_gate_channels as i64)))
                .sigmoid();
            let gate = gate.unsqueeze(3);
            &v + &gate * ve_t
        } else {
            v
        };

        let (cos, sin) = cos_sin;
        let q = apply_rotary_emb(&q, cos, sin);
        let k = apply_rotary_emb(&k, cos, sin);

        // RMSNorm on q and k
        let q = rms_norm(&q);
        let k = rms_norm(&k);

        let head_dim_f = self.head_dim as f64;
        let scale = 1.0f64 / (head_dim_f.sqrt());

        // GQA: repeat K and V heads to match Q heads BEFORE transpose
        let group_size = self.n_head / self.n_kv_head;
        let k = k.view([B, T, self.n_kv_head as i64, 1, self.head_dim as i64])
            .expand([B, T, self.n_kv_head as i64, group_size as i64, self.head_dim as i64], false)
            .reshape([B, T, self.n_head as i64, self.head_dim as i64]);
        let v = v.view([B, T, self.n_kv_head as i64, 1, self.head_dim as i64])
            .expand([B, T, self.n_kv_head as i64, group_size as i64, self.head_dim as i64], false)
            .reshape([B, T, self.n_head as i64, self.head_dim as i64]);

        let q = q.transpose(1, 2);
        let k = k.transpose(1, 2);
        let v = v.transpose(1, 2);

        let attn_weights = q.matmul(&k.transpose(-2, -1)) * scale;
        let attn_weights = self.apply_causal_window_mask(&attn_weights, window_size);
        let attn_weights = attn_weights.softmax(-1, Kind::Float);
        let output = attn_weights.matmul(&v);

        let output = output.transpose(1, 2).contiguous().view([B, T, self.n_embd as i64]);
        let output = self.c_proj.forward(&output);

        output
    }

    fn apply_causal_window_mask(&self, attn: &Tensor, window_size: (i64, i64)) -> Tensor {
        let (window, _) = window_size;
        let T = attn.size()[2];

        if window <= 0 {
            let mask = Tensor::full([1, 1, T, T], 1.0f64, (Kind::Float, attn.device()));
            let causal = mask.triu(1);
            return attn - &causal * 1e4f64;
        }

        let T_query = T;
        let T_key = T;
        let row_idx = Tensor::arange(T_query, (Kind::Int64, attn.device())).view([T_query, 1]);
        let col_idx = Tensor::arange(T_key, (Kind::Int64, attn.device())).view([1, T_key]);
        let dist = &row_idx - &col_idx;

        let mask = &dist.ge(0i64) * &dist.lt(window);
        let mask = mask.unsqueeze(0).unsqueeze(0).to_kind(Kind::Float);
        let mask_expanded = Tensor::full(&[1, 1, T_query, T_key], -1e4f64, (Kind::Float, attn.device()));
        attn + (Tensor::full(&[1, 1, T_query, T_key], 1.0, (Kind::Float, attn.device())) - &mask) * mask_expanded
    }
}

// ---------------------------------------------------------------------------
// MLP: Gated GeLU variant — F.relu(x).square()
// ---------------------------------------------------------------------------
pub struct MLP {
    pub c_fc: nn::Linear,
    pub c_proj: nn::Linear,
}

impl MLP {
    pub fn new(vs: &nn::Path, n_embd: usize) -> Self {
        let n_embd_i64 = n_embd as i64;
        let inner_dim = 4 * n_embd_i64;
        let bias_cfg = nn::LinearConfig { bias: false, ..Default::default() };
        let c_fc = nn::linear(vs / "c_fc", n_embd_i64, inner_dim, bias_cfg);
        let c_proj = nn::linear(vs / "c_proj", inner_dim, n_embd_i64, bias_cfg);
        MLP { c_fc, c_proj }
    }

    pub fn forward(&self, x: &Tensor) -> Tensor {
        let x = self.c_fc.forward(x).relu().square();
        self.c_proj.forward(&x)
    }
}

// ---------------------------------------------------------------------------
// Block
// ---------------------------------------------------------------------------
pub struct Block {
    pub attn: CausalSelfAttention,
    pub mlp: MLP,
}

impl Block {
    pub fn new(vs: &nn::Path, config: &GPTConfig, layer_idx: usize) -> Self {
        let attn = CausalSelfAttention::new(&(vs / "attn"), config, layer_idx);
        let mlp = MLP::new(&(vs / "mlp"), config.n_embd);
        Block { attn, mlp }
    }

    pub fn forward(
        &self,
        x: &Tensor,
        ve: Option<&Tensor>,
        cos_sin: (&Tensor, &Tensor),
        window_size: (i64, i64),
    ) -> Tensor {
        let mut out = x + self.attn.forward(&rms_norm(x), ve, cos_sin, window_size);
        out = &out + self.mlp.forward(&rms_norm(&out));
        out
    }
}

// ---------------------------------------------------------------------------
// GPT Config
// ---------------------------------------------------------------------------
#[derive(Clone, Debug)]
pub struct GPTConfig {
    pub sequence_len: usize,
    pub vocab_size: usize,
    pub n_layer: usize,
    pub n_head: usize,
    pub n_kv_head: usize,
    pub n_embd: usize,
    pub window_pattern: String,
}

// ---------------------------------------------------------------------------
// GPT Model
// ---------------------------------------------------------------------------
pub struct GPT {
    pub config: GPTConfig,
    pub window_sizes: Vec<(i64, i64)>,
    pub transformer_wte: nn::Embedding,
    pub blocks: Vec<Block>,
    pub lm_head: nn::Linear,
    pub resid_lambdas: Tensor,
    pub x0_lambdas: Tensor,
    pub value_embeds: std::collections::HashMap<usize, nn::Embedding>,
    pub cos: Tensor,
    pub sin: Tensor,
}

impl GPT {
    pub fn new(vs: &nn::Path, config: &GPTConfig) -> Self {
        let _sequence_len = config.sequence_len as i64;
        let vocab_size = config.vocab_size as i64;
        let n_layer = config.n_layer as i64;
        let n_head = config.n_head as i64;
        let n_kv_head = config.n_kv_head as i64;
        let n_embd = config.n_embd as i64;
        let head_dim = n_embd / n_head;

        let window_sizes = Self::compute_window_sizes(config);
        let kv_dim = n_kv_head * head_dim;

        let transformer_wte = nn::embedding(&(vs / "wte"), vocab_size, n_embd, Default::default());

        let blocks: Vec<Block> = (0..config.n_layer)
            .map(|i| Block::new(&(vs / &format!("h{}", i)), config, i))
            .collect();

        let bias_cfg = nn::LinearConfig { bias: false, ..Default::default() };
        let lm_head = nn::linear(&(vs / "lm_head"), n_embd, vocab_size, bias_cfg);

        // resid_lambdas and x0_lambdas as parameters with init values
        let resid_lambdas = vs.zeros("resid_lambdas", &[n_layer as i64]);
        let x0_lambdas = vs.zeros("x0_lambdas", &[n_layer as i64]);

        let mut value_embeds = std::collections::HashMap::new();
        for i in 0..config.n_layer {
            if has_ve(i, config.n_layer) {
                value_embeds.insert(
                    i,
                    nn::embedding(
                        &(vs / &format!("value_embeds_{}", i)),
                        vocab_size,
                        kv_dim,
                        Default::default(),
                    ),
                );
            }
        }

        let rotary_seq_len = config.sequence_len * 10;
        let (cos, sin) = precompute_rotary_embeddings(rotary_seq_len, head_dim as usize, &vs.device());

        GPT {
            config: config.clone(),
            window_sizes,
            transformer_wte,
            blocks,
            lm_head,
            resid_lambdas,
            x0_lambdas,
            value_embeds,
            cos,
            sin,
        }
    }

    pub fn init_weights(&mut self) {
        let n_embd = self.config.n_embd as i64;
        let _s = (3.0f64).sqrt() * (n_embd as f64).powf(-0.5);
        // tch initializes weights automatically
        let _ = _s;

        // Set resid_lambdas to 1.0 and x0_lambdas to 0.1
        let n_layer = self.config.n_layer as i64;
        let ones_vec = vec![1.0f64; n_layer as usize];
        let zeros_vec = vec![0.1f64; n_layer as usize];
        self.resid_lambdas = Tensor::from_slice(&ones_vec).to_device(self.resid_lambdas.device());
        self.x0_lambdas = Tensor::from_slice(&zeros_vec).to_device(self.x0_lambdas.device());

        // Initialize ve_gate to 0
        for block in &mut self.blocks {
            if let Some(ref mut ve_gate) = block.attn.ve_gate {
                ve_gate.ws = Tensor::zeros_like(&ve_gate.ws);
            }
        }
    }

    fn compute_window_sizes(config: &GPTConfig) -> Vec<(i64, i64)> {
        let pattern = config.window_pattern.to_uppercase();
        let long_window = config.sequence_len as i64;
        let short_window = long_window / 2;
        let mut window_sizes = Vec::new();

        for layer_idx in 0..config.n_layer {
            let char = pattern.chars().nth(layer_idx % pattern.len()).unwrap_or('L');
            let window = match char {
                'L' => long_window,
                'S' => short_window,
                _ => long_window,
            };
            window_sizes.push((window, 0));
        }

        if let Some(last) = window_sizes.last_mut() {
            *last = (long_window, 0);
        }

        window_sizes
    }

    pub fn estimate_flops(&self) -> f64 {
        let mut nparams = 0i64;
        nparams += self.config.vocab_size as i64 * self.config.n_embd as i64;
        for _ve in self.value_embeds.values() {
            nparams += self.config.vocab_size as i64 * (self.config.n_kv_head * self.config.n_embd / self.config.n_head) as i64;
        }
        nparams += self.config.n_embd as i64 * self.config.vocab_size as i64;
        nparams += 1 + 1;

        for _ in &self.blocks {
            let n_embd = self.config.n_embd as i64;
            let head_dim = n_embd / self.config.n_head as i64;
            let attn = n_embd * n_embd + 2 * n_embd * (self.config.n_kv_head as i64) * head_dim + n_embd * n_embd;
            let mlp = 2 * n_embd * 4 * n_embd;
            nparams += attn + mlp;
            if has_ve(self.blocks.len(), self.config.n_layer) {
                nparams += 32 * self.config.n_kv_head as i64;
            }
        }

        let value_embeds_numel = self.value_embeds.len() as i64 * self.config.vocab_size as i64 * (self.config.n_kv_head * self.config.n_embd / self.config.n_head) as i64;
        let nparams_exclude = self.config.vocab_size as i64 * self.config.n_embd as i64 + value_embeds_numel + 2;

        let h = self.config.n_head as f64;
        let q = self.config.n_embd as f64 / self.config.n_head as f64;
        let t = self.config.sequence_len as f64;

        let mut attn_flops = 0.0;
        for window_size in &self.window_sizes {
            let effective_seq = if window_size.0 < 0 {
                t
            } else {
                (window_size.0 as f64).min(t)
            };
            attn_flops += 12.0 * h * q * effective_seq;
        }

        6.0 * (nparams as f64 - nparams_exclude as f64) + attn_flops
    }

    pub fn num_scaling_params(&self) -> std::collections::HashMap<String, i64> {
        let wte = self.config.vocab_size as i64 * self.config.n_embd as i64;
        let kv_dim = self.config.n_kv_head as i64 * (self.config.n_embd as i64 / self.config.n_head as i64);
        let value_embeds = self.value_embeds.len() as i64 * self.config.vocab_size as i64 * kv_dim;
        let lm_head = self.config.n_embd as i64 * self.config.vocab_size as i64;

        let mut transformer_matrices: i64 = 0;
        for _block in &self.blocks {
            let n_embd = self.config.n_embd as i64;
            let head_dim = n_embd / self.config.n_head as i64;
            transformer_matrices += n_embd * (self.config.n_head as i64) * head_dim;
            transformer_matrices += n_embd * (self.config.n_kv_head as i64) * head_dim;
            transformer_matrices += n_embd * (self.config.n_kv_head as i64) * head_dim;
            transformer_matrices += n_embd * n_embd;
            transformer_matrices += n_embd * 4 * n_embd;
            transformer_matrices += 4 * n_embd * n_embd;
        }

        let scalars = 2i64;
        let total = wte + value_embeds + lm_head + transformer_matrices + scalars;

        let mut map = std::collections::HashMap::new();
        map.insert("wte".to_string(), wte);
        map.insert("value_embeds".to_string(), value_embeds);
        map.insert("lm_head".to_string(), lm_head);
        map.insert("transformer_matrices".to_string(), transformer_matrices);
        map.insert("scalars".to_string(), scalars);
        map.insert("total".to_string(), total);
        map
    }

    pub fn forward(&self, idx: &Tensor, targets: Option<&Tensor>) -> Tensor {
        let (_B, T) = (idx.size()[0], idx.size()[1]);
        assert!(T as i64 <= self.cos.size()[1]);

        let cos = self.cos.i((.., ..T as i64, ..));
        let sin = self.sin.i((.., ..T as i64, ..));
        let cos_sin = (&cos, &sin);

        let mut x = self.transformer_wte.forward(idx);
        x = rms_norm(&x);
        let x0 = x.shallow_clone();

        for (i, block) in self.blocks.iter().enumerate() {
            let r_lambda = self.resid_lambdas.i(i as i64);
            let x0_lambda = self.x0_lambdas.i(i as i64);
            x = &r_lambda * &x + &x0_lambda * &x0;

            let ve = self.value_embeds.get(&i).map(|ve| ve.forward(idx));
            let window_size = self.window_sizes[i];
            x = block.forward(&x, ve.as_ref(), cos_sin, window_size);
        }

        x = rms_norm(&x);

        let logits = self.lm_head.forward(&x);
        let logits = logits.to_kind(Kind::Float);
        let softcap = 15.0f64;
        let logits = softcap * (&logits / softcap).tanh();

        if let Some(targets) = targets {
            let loss = Self::cross_entropy(&logits, targets, false);
            loss
        } else {
            logits
        }
    }

    fn cross_entropy(logits: &Tensor, targets: &Tensor, _ignore_index: bool) -> Tensor {
        let (B, T, vocab_size) = (logits.size()[0], logits.size()[1], logits.size()[2]);
        let logits_flat = logits.view([B * T, vocab_size]);
        let targets_flat = targets.view([B * T]);

        let log_probs = logits_flat.log_softmax(-1, Kind::Float);

        let indices = targets_flat.unsqueeze(1).expand([-1, vocab_size], false).to_kind(Kind::Int64);
        let target_log_probs = log_probs.gather(1, &indices, false);

        if _ignore_index {
            let mask = &targets.view([-1]).ge(0i64);
            let loss = &(-&target_log_probs) * &mask.to_kind(Kind::Float);
            let loss_sum = loss.sum_dim_intlist(&[0i64][..], false, Kind::Float);
            let mask_sum = mask.to_kind(Kind::Float).sum_dim_intlist(&[0i64][..], false, Kind::Float);
            loss_sum / mask_sum.clamp_min(1.0f64)
        } else {
            -&target_log_probs.mean(Kind::Float)
        }
    }
}
