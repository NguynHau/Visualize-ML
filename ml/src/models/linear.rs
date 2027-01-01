//! Mô hình có biên là đường thẳng w·x + b = 0: SVM tuyến tính, Logistic, Perceptron, LDA.

use super::{Classifier, Squash};
use crate::{field::Grid, metrics::{sigmoid, LossKind}, project::Plane, rng::Rng, Point};
use std::sync::Arc;

enum Rule {
    Svm { lambda: f64, lr: f64 },
    Logistic { lambda: f64, lr: f64 },
    Perceptron { lr: f64, rng: Rng, order: Vec<usize> },
    /// Nghiệm đóng, không học thêm.
    Fixed,
}

pub struct Linear {
    data: Arc<Plane>,
    w: [f64; 2],
    b: f64,
    rule: Rule,
    scores: Vec<f64>,
}

impl Linear {
    fn new(data: Arc<Plane>, w: [f64; 2], b: f64, rule: Rule) -> Self {
        let mut m = Linear { scores: vec![0.0; data.p.len()], data, w, b, rule };
        m.refresh();
        m
    }

    /// Bước học chia cho trung bình |x|² nên không phân kỳ khi tọa độ lớn.
    fn rate(data: &Plane, lr: f64) -> f64 {
        lr / data.mean_sq().max(1.0)
    }

    pub fn svm(data: Arc<Plane>, lambda: f64, lr: f64) -> Self {
        let lr = Self::rate(&data, lr);
        Self::new(data, [0.0; 2], 0.0, Rule::Svm { lambda, lr })
    }

    pub fn logistic(data: Arc<Plane>, lambda: f64, lr: f64) -> Self {
        let lr = Self::rate(&data, lr);
        Self::new(data, [0.0; 2], 0.0, Rule::Logistic { lambda, lr })
    }

    pub fn perceptron(data: Arc<Plane>, lr: f64, seed: u64) -> Self {
        let order = data.train.clone();
        Self::new(data, [0.0; 2], 0.0, Rule::Perceptron { lr, rng: Rng::new(seed), order })
    }

    pub fn fixed(data: Arc<Plane>, w: [f64; 2], b: f64) -> Self {
        Self::new(data, w, b, Rule::Fixed)
    }

    fn refresh(&mut self) {
        for (s, p) in self.scores.iter_mut().zip(&self.data.p) {
            *s = self.w[0] * p[0] + self.w[1] * p[1] + self.b;
        }
    }

    /// Bước theo âm gradient của mất mát trung bình, rồi co trọng số theo L2.
    /// Phép co viết ở dạng ẩn 1/(1 + ηλ) nên ổn định với mọi λ và η.
    fn descend(&mut self, lr: f64, lambda: f64, grad: impl Fn(f64, f64) -> f64) {
        let m = self.data.train.len() as f64;
        let mut g = [0.0; 3];
        for &i in &self.data.train {
            let c = grad(self.scores[i], self.data.sign(i));
            g[0] += c * self.data.p[i][0];
            g[1] += c * self.data.p[i][1];
            g[2] += c;
        }
        let shrink = 1.0 / (1.0 + lr * lambda);
        self.w = [(self.w[0] - lr * g[0] / m) * shrink, (self.w[1] - lr * g[1] / m) * shrink];
        self.b -= lr * g[2] / m;
    }
}

impl Classifier for Linear {
    fn iterative(&self) -> bool {
        !matches!(self.rule, Rule::Fixed)
    }

    fn step(&mut self) -> bool {
        match &mut self.rule {
            Rule::Fixed => return true,
            Rule::Svm { lambda, lr } => {
                let (lambda, lr) = (*lambda, *lr);
                self.descend(lr, lambda, |s, y| if y * s < 1.0 { -y } else { 0.0 });
            }
            Rule::Logistic { lambda, lr } => {
                let (lambda, lr) = (*lambda, *lr);
                self.descend(lr, lambda, |s, y| -y * sigmoid(-y * s));
            }
            Rule::Perceptron { lr, rng, order } => {
                rng.shuffle(order);
                let mut mistakes = 0;
                for &i in order.iter() {
                    let (p, y) = (self.data.p[i], self.data.sign(i));
                    if y * (self.w[0] * p[0] + self.w[1] * p[1] + self.b) <= 0.0 {
                        self.w[0] += *lr * y * p[0];
                        self.w[1] += *lr * y * p[1];
                        self.b += *lr * y;
                        mistakes += 1;
                    }
                }
                self.refresh();
                return mistakes == 0;
            }
        }
        self.refresh();
        false
    }

    fn scores(&self) -> &[f64] {
        &self.scores
    }

    fn score(&self, p: Point) -> f64 {
        self.w[0] * p[0] + self.w[1] * p[1] + self.b
    }

    fn resolution(&self) -> (usize, usize) {
        // Đường thẳng được nội suy chính xác trên mọi lưới; Perceptron cần mịn hơn vì tô theo dấu.
        if matches!(self.rule, Rule::Perceptron { .. }) { (240, 168) } else { (80, 56) }
    }

    fn fill_row(&mut self, g: &Grid, row: usize, out: &mut [f32]) {
        let base = self.w[1] * g.y(row) + self.b;
        for (i, o) in out.iter_mut().enumerate() {
            *o = (self.w[0] * g.x(i) + base) as f32;
        }
    }

    fn squash(&self) -> Squash {
        match self.rule {
            Rule::Svm { .. } => Squash::Margin,
            Rule::Logistic { .. } | Rule::Fixed => Squash::Logit,
            Rule::Perceptron { .. } => Squash::Sign,
        }
    }

    fn loss_kind(&self) -> LossKind {
        match self.rule {
            Rule::Svm { .. } => LossKind::Hinge,
            Rule::Logistic { .. } | Rule::Fixed => LossKind::Log,
            Rule::Perceptron { .. } => LossKind::ZeroOne,
        }
    }

    fn summary(&self) -> Vec<(&'static str, String)> {
        let mut out = vec![
            ("w₁", format!("{:.3}", self.w[0])),
            ("w₂", format!("{:.3}", self.w[1])),
            ("b", format!("{:.3}", self.b)),
        ];
        if let Rule::Svm { .. } = self.rule {
            let n = self.w[0].hypot(self.w[1]);
            out.push(("Độ rộng biên 2/‖w‖", if n > 1e-9 { format!("{:.2}", 2.0 / n) } else { "–".into() }));
            out.push(("Điểm trong biên", format!("{} / {}", self.margin_points().len(), self.data.train.len())));
        }
        out
    }

    fn margin_points(&self) -> Vec<usize> {
        match self.rule {
            Rule::Svm { .. } => super::svm::inside_margin(&self.data, &self.scores),
            _ => Vec::new(),
        }
    }
}
