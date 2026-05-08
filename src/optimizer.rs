// optimizer.rs — Muon + AdamW fused optimizer
#![allow(non_snake_case)]
// Port of train.py optimizer section (lines 297-427)
//
// Simplified approach: uses tch::Tensor operations directly
// instead of trying to replicate torch.compile fused kernels.
// Gradients are retrieved via tch's backward() → tensor.grad().

use anyhow::Result;
use tch::{Device, IndexOp, Kind, Tensor};

/// Polar express coefficients (line 297-303)
pub const POLAR_EXPRESS_COEFFS: [(f64, f64, f64); 5] = [
    (8.156554524902461, -22.48329292557795, 15.878769915207462),
    (4.042929935166739, -2.808917465908714, 0.5000178451051316),
    (3.8916678022926607, -2.772484153217685, 0.5060648178503393),
    (3.285753657755655, -2.3681294933425376, 0.46449024233003106),
    (2.3465413258596377, -1.7097828382687081, 0.42323551169305323),
];

fn scalar_tensor(val: f64, kind: Kind, device: Device) -> Tensor {
    Tensor::full([1], val, (kind, device))
}

/// AdamW fused step
pub fn adamw_step_fused(
    p: &mut Tensor,
    grad: &Tensor,
    exp_avg: &mut Tensor,
    exp_avg_sq: &mut Tensor,
    step_t: f64,
    lr_t: f64,
    beta1_t: f64,
    beta2_t: f64,
    eps_t: f64,
    wd_t: f64,
) {
    // Clone p before borrowing it via .device()/.kind() so the borrow is on the clone
    let pc = p.shallow_clone();
    let device = pc.device();
    let kind = pc.kind();

    // p *= (1 - lr * wd)
    let decay = 1.0 - lr_t * wd_t;
    let pc_decay = pc.shallow_clone();
    p.copy_(&(pc_decay * scalar_tensor(decay, kind, device)));

    // exp_avg = lerp(grad, 1 - beta1) → exp_avg * beta1 + grad * (1-beta1)
    *exp_avg = exp_avg.lerp(grad, 1.0 - beta1_t);

    // exp_avg_sq = lerp(grad^2, 1 - beta2)
    *exp_avg_sq = exp_avg_sq.lerp(&(grad.pow_tensor_scalar(2.0)), 1.0 - beta2_t);

    // bias correction
    let bias1 = 1.0 - beta1_t.powf(step_t);
    let bias2 = 1.0 - beta2_t.powf(step_t);

    // AdamW update
    let denom = (&*exp_avg_sq / scalar_tensor(bias2, kind, device)).sqrt() + eps_t;
    let step_size = lr_t / bias1;
    let update = (&*exp_avg / &denom) * step_size;
    *p = &pc - update;
}

/// Muon step — polar express orthogonalization + NorMuon variance reduction
pub fn muon_step_fused(
    stacked_grads: &mut Tensor,
    stacked_params: &mut Tensor,
    momentum_buffer: &mut Tensor,
    second_momentum_buffer: &mut Tensor,
    momentum_t: f64,
    lr_t: f64,
    wd_t: f64,
    beta2_t: f64,
    ns_steps: usize,
    red_dim: i64,
) {
    let kind = stacked_grads.kind();
    let device = stacked_grads.device();

    // Nesterov momentum
    *momentum_buffer = momentum_buffer.lerp(stacked_grads, 1.0 - momentum_t);
    let mut g = stacked_grads.lerp(momentum_buffer, momentum_t);

    // Polar express orthogonalization
    let mut x = g.shallow_clone();
    // norm(2.0, dims, keep) → in tch 0.23: x.norm() gives L2; use x / x.norm()
    // For per-row normalization: divide each row by its L2 norm
    let (_rows, _cols) = (x.size()[0], x.size()[1]);
    let norm = (x.square().sum_dim_intlist(&[1i64][..], false, Kind::Float).sqrt()).unsqueeze(1);
    let norm = (&norm + scalar_tensor(1e-6, kind, device)) * scalar_tensor(1.02, kind, device);
    x = &x / &norm;

    if x.size()[x.dim() - 2] > x.size()[x.dim() - 1] {
        // Tall: use X @ X^T for polarization
        for &(a, b, c) in &POLAR_EXPRESS_COEFFS[..ns_steps.min(POLAR_EXPRESS_COEFFS.len())] {
            let a_t = scalar_tensor(a, kind, device);
            let b_t = scalar_tensor(b, kind, device);
            let c_t = scalar_tensor(c, kind, device);
            let A = &x.matmul(&x.transpose(-2, -1));
            let B = &b_t * A + &c_t * &(A.matmul(A));
            x = &a_t * &x + &B.matmul(&x);
        }
    } else {
        // Wide/square: use X^T @ X
        for &(a, b, c) in &POLAR_EXPRESS_COEFFS[..ns_steps.min(POLAR_EXPRESS_COEFFS.len())] {
            let a_t = scalar_tensor(a, kind, device);
            let b_t = scalar_tensor(b, kind, device);
            let c_t = scalar_tensor(c, kind, device);
            let A = &x.transpose(-2, -1).matmul(&x);
            let B = &b_t * A + &c_t * &(A.matmul(A));
            x = &a_t * &x + &x.matmul(&B);
        }
    }
    g = x;

    // NorMuon variance reduction
    let v_mean = &g.pow_tensor_scalar(2.0).mean_dim(&[red_dim as i64][..], true, kind);
    let red_dim_size = g.size()[red_dim as usize] as f64;
    let v_norm_sq = &v_mean.sum_dim_intlist(&[-2i64, -1][..], true, kind) * red_dim_size;
    let v_norm = v_norm_sq.sqrt();

    *second_momentum_buffer = second_momentum_buffer.lerp(
        &v_mean.to_kind(second_momentum_buffer.kind()),
        1.0 - beta2_t,
    );

    let step_size = second_momentum_buffer.clamp_min(1e-10).rsqrt();
    let scaled_sq_sum = v_mean * red_dim_size * &step_size.pow_tensor_scalar(2.0);
    let v_norm_new = scaled_sq_sum.sum_dim_intlist(&[-2i64, -1][..], true, kind).sqrt();
    let final_scale = &step_size * &(&v_norm / &v_norm_new.clamp_min(1e-10));
    g = &g * &final_scale.to_kind(g.kind());

    // Cautious weight decay + parameter update
    let product = &g * &*stacked_params;
    let mask = product.ge(0.0f64);
    let decay_term = &mask.to_kind(kind) * scalar_tensor(wd_t, kind, device);
    let update = &g * scalar_tensor(lr_t, kind, device) + &*stacked_params * decay_term;
    stacked_params.copy_(&(&*stacked_params - update));
}

/// Parameter kind for optimizer grouping
#[derive(Clone, Debug, PartialEq)]
pub enum ParamKind {
    AdamW,
    Muon,
}

impl std::fmt::Display for ParamKind {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ParamKind::AdamW => write!(f, "adamw"),
            ParamKind::Muon => write!(f, "muon"),
        }
    }
}

/// Optimizer parameter group
pub struct ParamGroup {
    pub kind: ParamKind,
    pub params: Vec<Tensor>,
    pub grads: Vec<Tensor>,
    pub lr: f64,
    pub betas: (f64, f64),
    pub eps: f64,
    pub weight_decay: f64,
    pub momentum: Option<f64>,
    pub beta2: Option<f64>,
    pub ns_steps: usize,
}

impl ParamGroup {
    pub fn adamw(params: Vec<Tensor>, lr: f64, betas: (f64, f64), eps: f64, weight_decay: f64) -> Self {
        ParamGroup {
            kind: ParamKind::AdamW,
            params,
            grads: Vec::new(),
            lr,
            betas,
            eps,
            weight_decay,
            momentum: None,
            beta2: None,
            ns_steps: 0,
        }
    }

    pub fn muon(
        params: Vec<Tensor>,
        lr: f64,
        betas: (f64, f64),
        eps: f64,
        weight_decay: f64,
        momentum: f64,
        beta2: f64,
        ns_steps: usize,
    ) -> Self {
        ParamGroup {
            kind: ParamKind::Muon,
            params,
            grads: Vec::new(),
            lr,
            betas,
            eps,
            weight_decay,
            momentum: Some(momentum),
            beta2: Some(beta2),
            ns_steps,
        }
    }
}

/// Per-parameter AdamW state
#[derive(Debug)]
pub struct AdamWState {
    step: i64,
    exp_avg: Tensor,
    exp_avg_sq: Tensor,
}

/// Per-group Muon state
#[derive(Debug)]
pub struct MuonState {
    momentum_buffer: Tensor,
    second_momentum_buffer: Tensor,
}

/// Main optimizer
pub struct Optimizer {
    pub groups: Vec<ParamGroup>,
    pub adamw_states: Vec<AdamWState>,
    pub muon_states: Vec<MuonState>,
}

impl Optimizer {
    pub fn new(groups: Vec<ParamGroup>) -> Self {
        let mut adamw_states = Vec::new();
        let mut muon_states = Vec::new();

        for group in &groups {
            match group.kind {
                ParamKind::AdamW => {
                    for i in 0..group.params.len() {
                        let shape = group.params[i].size();
                        let dev = group.params[i].device();
                        adamw_states.push(AdamWState {
                            step: 0,
                            exp_avg: Tensor::zeros(&shape, (Kind::Float, dev)),
                            exp_avg_sq: Tensor::zeros(&shape, (Kind::Float, dev)),
                        });
                    }
                }
                ParamKind::Muon => {
                    if group.params.is_empty() {
                        continue;
                    }
                    let first = &group.params[0];
                    let shape = first.size();
                    let num_params = group.params.len() as i64;

                    let (mom_shape, smom_shape) = if shape.len() >= 2 {
                        let last_dim = shape[shape.len() - 2] as i64;
                        let second_last = shape[shape.len() - 1] as i64;
                        if last_dim >= second_last {
                            let mut m = shape.clone();
                            m[shape.len() - 1] = 1;
                            let mut s = vec![num_params];
                            s.extend(&shape[..shape.len() - 2]);
                            s.push(1);
                            (m, s)
                        } else {
                            let mut m = shape.clone();
                            m[shape.len() - 2] = 1;
                            let mut s = vec![num_params, 1];
                            s.extend(&shape[..shape.len() - 2]);
                            (m, s)
                        }
                    } else {
                        let m = shape.clone();
                        let s = vec![0i64];
                        (m, s)
                    };

                    muon_states.push(MuonState {
                        momentum_buffer: Tensor::zeros(&mom_shape, (Kind::Float, first.device())),
                        second_momentum_buffer: Tensor::zeros(&smom_shape, (Kind::Float, first.device())),
                    });
                }
            }
        }

        Optimizer {
            groups,
            adamw_states,
            muon_states,
        }
    }

    pub fn step(&mut self) -> Result<()> {
        let mut adamw_idx = 0;
        let mut muon_idx = 0;

        for group in &mut self.groups {
            match group.kind {
                ParamKind::AdamW => {
                    for (i, param) in group.params.iter_mut().enumerate() {
                        let grad = group.grads[i].shallow_clone();
                        let state = &mut self.adamw_states[adamw_idx + i];
                        state.step += 1;

                        let (lr, beta1, beta2, eps, wd) = (
                            group.lr,
                            group.betas.0,
                            group.betas.1,
                            group.eps,
                            group.weight_decay,
                        );

                        adamw_step_fused(
                            param,
                            &grad,
                            &mut state.exp_avg,
                            &mut state.exp_avg_sq,
                            state.step as f64,
                            lr,
                            beta1,
                            beta2,
                            eps,
                            wd,
                        );
                    }
                    adamw_idx += group.params.len();
                }
                ParamKind::Muon => {
                    if group.params.is_empty() {
                        continue;
                    }

                    let momentum = group.momentum.unwrap_or(0.9);
                    let beta2 = group.beta2.unwrap_or(0.95);
                    let lr = group.lr;
                    let wd = group.weight_decay;
                    let ns_steps = group.ns_steps;

                    let stacked_p: Tensor = {
                        let mut stacked = Vec::new();
                        for p in &group.params {
                            stacked.push(p.shallow_clone().unsqueeze(0));
                        }
                        Tensor::cat(&stacked, 0)
                    };

                    let stacked_g: Tensor = {
                        let mut stacked = Vec::new();
                        for g in &group.grads {
                            stacked.push(g.shallow_clone().unsqueeze(0));
                        }
                        Tensor::cat(&stacked, 0)
                    };

                    let base_shape = group.params[0].size();
                    let red_dim = if base_shape.len() >= 2 {
                        if base_shape[base_shape.len() - 2] >= base_shape[base_shape.len() - 1] {
                            base_shape.len() as i64 - 2
                        } else {
                            base_shape.len() as i64 - 1
                        }
                    } else {
                        0
                    };

                    let state = &mut self.muon_states[muon_idx];

                    let mut s_p = stacked_p.shallow_clone();
                    let mut s_g = stacked_g.shallow_clone();

                    muon_step_fused(
                        &mut s_g,
                        &mut s_p,
                        &mut state.momentum_buffer,
                        &mut state.second_momentum_buffer,
                        momentum,
                        lr,
                        wd,
                        beta2,
                        ns_steps,
                        red_dim,
                    );

                    // Split back and assign to individual params
                    for (i, param) in group.params.iter_mut().enumerate() {
                        let new_p = s_p.i(i as i64);
                        // Copy data from GPU tensor into new tensor with original shape
                        let new_tensor = new_p.to_device(param.device());
                        param.copy_(&new_tensor);
                    }

                    muon_idx += 1;
                }
            }
        }

        Ok(())
    }

    pub fn create_autoresearch_groups(
        params: Vec<Tensor>,
        lr: f64,
        adamw_beta1: f64,
        adamw_beta2: f64,
        muon_beta1: f64,
        muon_beta2: f64,
    ) -> Vec<ParamGroup> {
        let mut matrix_params = Vec::new();
        let mut scalar_params = Vec::new();

        for p in params {
            let shape = p.size();
            if shape.len() >= 2 {
                matrix_params.push(p);
            } else {
                scalar_params.push(p);
            }
        }

        let mut groups = Vec::new();

        if !scalar_params.is_empty() {
            groups.push(ParamGroup::adamw(
                std::mem::take(&mut scalar_params),
                lr,
                (adamw_beta1, adamw_beta2),
                1e-8,
                0.0,
            ));
        }

        if !matrix_params.is_empty() {
            groups.push(ParamGroup::muon(
                std::mem::take(&mut matrix_params),
                lr * 0.01,
                (muon_beta1, muon_beta2),
                1e-8,
                0.1,
                0.9,
                0.95,
                1,
            ));
        }

        groups
    }
}
