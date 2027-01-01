//! SVM với kernel phi tuyến: f(x) = Σ αᵢ K(xᵢ, x) + b, học bằng hạ dưới gradient trong không gian kernel.

use super::{Classifier, Squash};
use crate::{field::Grid, metrics::LossKind, project::Plane, Point};
use std::sync::Arc;

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Kernel {
    Linear,
    Rbf { gamma: f64 },
    Poly { degree: u32 },
    Sigmoid,
}

/// Xấp xỉ hữu tỉ của tanh, sai số dưới 1e-4; viết không rẽ nhánh để trình biên dịch gom SIMD.
fn tanh(x: f32) -> f32 {
    let x = x.clamp(-4.97, 4.97);
    let x2 = x * x;
    let p = x * (135135.0 + x2 * (17325.0 + x2 * (378.0 + x2)));
    let q = 135135.0 + x2 * (62370.0 + x2 * (3150.0 + x2 * 28.0));
    p / q
}

impl Kernel {
    /// Hệ số 0.2 và 0.1 giữ giá trị kernel không quá lớn trên vùng vẽ.
    pub fn eval(self, a: Point, b: Point) -> f32 {
        let dot = a[0] * b[0] + a[1] * b[1];
        match self {
            Kernel::Linear => dot as f32,
            Kernel::Rbf { gamma } => (-gamma * ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2))).exp() as f32,
            Kernel::Poly { degree } => (0.2 * dot + 1.0).powi(degree as i32) as f32,
            Kernel::Sigmoid => tanh(0.1 * dot as f32),
        }
    }
}

pub(super) fn inside_margin(data: &Plane, scores: &[f64]) -> Vec<usize> {
    data.train.iter().copied().filter(|&i| data.sign(i) * scores[i] <= 1.0 + 1e-3).collect()
}

pub struct KernelSvm {
    data: Arc<Plane>,
    kernel: Kernel,
    lambda: f64,
    rate: f64,
    alpha: Vec<f32>,
    b: f64,
    /// K(xᵢ, xⱼ) với i thuộc tập học và j là mọi điểm.
    gram: Vec<f32>,
    /// Σ αᵢ K(xᵢ, xⱼ) cho mọi điểm j, cập nhật dần theo từng epoch.
    g: Vec<f32>,
    scores: Vec<f64>,
    /// Với RBF: exp(-γ(xᵢ - x)²) cho từng cột của lưới.
    columns: Option<(Grid, Vec<f32>)>,
}

impl KernelSvm {
    pub fn new(data: Arc<Plane>, kernel: Kernel, lambda: f64, lr: f64) -> Self {
        let n = data.p.len();
        let m = data.train.len();
        let mut gram = Vec::with_capacity(m * n);
        for &i in &data.train {
            gram.extend(data.p.iter().map(|&q| kernel.eval(data.p[i], q)));
        }
        let diag: f64 = data.train.iter().map(|&i| kernel.eval(data.p[i], data.p[i]).abs() as f64).sum();
        KernelSvm {
            kernel,
            lambda,
            rate: lr / (diag / m.max(1) as f64).max(1.0),
            alpha: vec![0.0; m],
            b: 0.0,
            gram,
            g: vec![0.0; n],
            scores: vec![0.0; n],
            columns: None,
            data,
        }
    }
}

impl Classifier for KernelSvm {
    fn iterative(&self) -> bool {
        true
    }

    fn step(&mut self) -> bool {
        let n = self.data.p.len();
        let gain = self.rate / self.data.train.len() as f64;
        let mut db = 0.0;
        for (t, &i) in self.data.train.iter().enumerate() {
            let y = self.data.sign(i);
            if y * self.scores[i] < 1.0 {
                let c = (gain * y) as f32;
                self.alpha[t] += c;
                db += gain * y;
                for (g, k) in self.g.iter_mut().zip(&self.gram[t * n..(t + 1) * n]) {
                    *g += c * k;
                }
            }
        }
        let shrink = (1.0 / (1.0 + self.rate * self.lambda)) as f32;
        self.alpha.iter_mut().for_each(|a| *a *= shrink);
        self.b += db;
        for (s, g) in self.scores.iter_mut().zip(&mut self.g) {
            *g *= shrink;
            *s = *g as f64 + self.b;
        }
        false
    }

    fn scores(&self) -> &[f64] {
        &self.scores
    }

    fn score(&self, p: Point) -> f64 {
        let s: f64 = self
            .data
            .train
            .iter()
            .zip(&self.alpha)
            .filter(|(_, a)| **a != 0.0)
            .map(|(&i, &a)| (a * self.kernel.eval(self.data.p[i], p)) as f64)
            .sum();
        s + self.b
    }

    fn resolution(&self) -> (usize, usize) {
        // Hàm điểm số trơn nên lưới thưa kèm nội suy vẫn cho biên chính xác.
        (110, 77)
    }

    fn fill_row(&mut self, grid: &Grid, row: usize, out: &mut [f32]) {
        out.fill(self.b as f32);
        let y = grid.y(row);
        let w = grid.w;
        match self.kernel {
            Kernel::Rbf { gamma } => {
                // exp(-γ|x - z|²) tách thành tích theo từng trục nên mỗi ô chỉ còn một phép nhân cộng.
                if self.columns.as_ref().map(|c| c.0) != Some(*grid) {
                    let mut table = Vec::with_capacity(self.data.train.len() * w);
                    for &i in &self.data.train {
                        let x = self.data.p[i][0];
                        table.extend((0..w).map(|c| (-gamma * (grid.x(c) - x).powi(2)).exp() as f32));
                    }
                    self.columns = Some((*grid, table));
                }
                let table = &self.columns.as_ref().unwrap().1;
                for (t, &i) in self.data.train.iter().enumerate() {
                    let c = self.alpha[t] * (-gamma * (y - self.data.p[i][1]).powi(2)).exp() as f32;
                    if c.abs() > 1e-9 {
                        for (o, e) in out.iter_mut().zip(&table[t * w..(t + 1) * w]) {
                            *o += c * e;
                        }
                    }
                }
            }
            kernel => {
                let (x0, dx) = (grid.x(0) as f32, (grid.x(1) - grid.x(0)) as f32);
                for (t, &i) in self.data.train.iter().enumerate() {
                    let a = self.alpha[t];
                    if a == 0.0 {
                        continue;
                    }
                    let p = self.data.p[i];
                    let (px, c) = (p[0] as f32, (p[1] * y) as f32);
                    for (i, o) in out.iter_mut().enumerate() {
                        let dot = px * (x0 + dx * i as f32) + c;
                        *o += a * match kernel {
                            Kernel::Poly { degree } => (0.2 * dot + 1.0).powi(degree as i32),
                            Kernel::Sigmoid => tanh(0.1 * dot),
                            _ => dot,
                        };
                    }
                }
            }
        }
    }

    fn squash(&self) -> Squash {
        Squash::Margin
    }

    fn loss_kind(&self) -> LossKind {
        LossKind::Hinge
    }

    fn summary(&self) -> Vec<(&'static str, String)> {
        vec![
            ("b", format!("{:.3}", self.b)),
            ("Σ|αᵢ|", format!("{:.2}", self.alpha.iter().map(|a| a.abs()).sum::<f32>())),
            ("Điểm trong biên", format!("{} / {}", self.margin_points().len(), self.data.train.len())),
        ]
    }

    fn margin_points(&self) -> Vec<usize> {
        inside_margin(&self.data, &self.scores)
    }
}

#[cfg(test)]
#[test]
fn tanh_is_accurate() {
    for i in -400..=400 {
        let x = i as f32 * 0.01;
        assert!((tanh(x) - x.tanh()).abs() < 2e-4, "{x}");
    }
}
