//! Gaussian Naive Bayes: mỗi trục, trong mỗi lớp, là một phân phối chuẩn độc lập.

use super::{Classifier, Squash};
use crate::{metrics::LossKind, project::Plane, Point};
use std::sync::Arc;

#[derive(Clone, Copy, Default)]
struct Class {
    mean: [f64; 2],
    var: [f64; 2],
    log_prior: f64,
}

impl Class {
    fn log_joint(&self, p: Point) -> f64 {
        (0..2).fold(self.log_prior, |s, d| {
            s - 0.5 * ((std::f64::consts::TAU * self.var[d]).ln() + (p[d] - self.mean[d]).powi(2) / self.var[d])
        })
    }
}

pub struct Bayes {
    classes: [Class; 2],
    scores: Vec<f64>,
}

pub(super) fn mean_var(data: &Plane, class: Option<u8>) -> (usize, [f64; 2], [f64; 2]) {
    let pts: Vec<Point> =
        data.train.iter().filter(|&&i| class.is_none_or(|c| data.y[i] == c)).map(|&i| data.p[i]).collect();
    let n = pts.len().max(1) as f64;
    let mean = [0, 1].map(|d| pts.iter().map(|p| p[d]).sum::<f64>() / n);
    let var = [0, 1].map(|d| pts.iter().map(|p| (p[d] - mean[d]).powi(2)).sum::<f64>() / n);
    (pts.len(), mean, var)
}

impl Bayes {
    pub fn new(data: Arc<Plane>, smoothing: f64) -> Self {
        // Làm mượt theo tỉ lệ phương sai lớn nhất (giống scikit-learn) nên không phụ thuộc đơn vị đo.
        let (total, _, all) = mean_var(&data, None);
        let eps = (smoothing * all[0].max(all[1])).max(1e-9);
        let classes = [0, 1].map(|c| {
            let (n, mean, var) = mean_var(&data, Some(c));
            Class { mean, var: var.map(|v| v + eps), log_prior: (n.max(1) as f64 / total.max(1) as f64).ln() }
        });
        let mut m = Bayes { classes, scores: Vec::new() };
        m.scores = data.p.iter().map(|&p| m.score(p)).collect();
        m
    }
}

impl Classifier for Bayes {
    fn scores(&self) -> &[f64] {
        &self.scores
    }
    fn score(&self, p: Point) -> f64 {
        self.classes[1].log_joint(p) - self.classes[0].log_joint(p)
    }
    fn squash(&self) -> Squash {
        Squash::Logit
    }
    fn loss_kind(&self) -> LossKind {
        LossKind::Log
    }
    fn summary(&self) -> Vec<(&'static str, String)> {
        let pair = |v: [f64; 2]| format!("({:.2}; {:.2})", v[0], v[1]);
        let [a, b] = self.classes;
        vec![
            ("Trung bình lớp A", pair(a.mean)),
            ("Trung bình lớp B", pair(b.mean)),
            ("Độ lệch chuẩn lớp A", pair(a.var.map(f64::sqrt))),
            ("Độ lệch chuẩn lớp B", pair(b.var.map(f64::sqrt))),
        ]
    }
}
