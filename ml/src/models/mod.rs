//! Chín thuật toán phân loại nhị phân dùng chung một giao diện `Classifier`.

mod bayes;
mod knn;
mod lda;
mod linear;
mod robust;
mod svm;
mod tree;

pub use knn::Metric;
pub use robust::{Moment, Robust, Rounds, Screening, Solution, Verdict};
pub use svm::Kernel;

use crate::{field::{Grid, View}, metrics::LossKind, project::Plane, Point};
use std::sync::Arc;

/// Loại mô hình kèm siêu tham số.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Spec {
    Svm { kernel: Kernel, lambda: f64, lr: f64 },
    /// `t` là tỉ lệ ρ/ρ_crit; có `rounds` thì kèm sàng lọc an toàn.
    Robust { c: f64, t: f64, tol: f64, rounds: Option<Rounds> },
    Logistic { lambda: f64, lr: f64 },
    Perceptron { lr: f64, seed: u64 },
    Knn { k: usize, metric: Metric },
    Tree { depth: usize, min_split: usize },
    Bayes { smoothing: f64 },
    Lda { shrinkage: f64 },
}

/// Cách đổi điểm số thành độ tin cậy trong [-1, 1] để tô màu.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Squash {
    /// Điểm số là log-odds: độ tin cậy là 2P(B) - 1.
    Logit,
    /// Điểm số là khoảng cách theo biên, cắt ở ±1.
    Margin,
    /// Chỉ có dấu là có nghĩa.
    Sign,
}

impl Squash {
    pub fn apply(self, s: f32) -> f32 {
        match self {
            Squash::Logit => (s * 0.5).tanh(),
            Squash::Margin => s.clamp(-1.0, 1.0),
            Squash::Sign => if s > 0.0 { 1.0 } else { -1.0 },
        }
    }
}

/// Các hàng xóm của một điểm truy vấn trong KNN.
pub struct Neighbors {
    pub indices: Vec<usize>,
    pub radius: f64,
    pub metric: Metric,
}

pub trait Classifier {
    /// Mô hình có học dần theo epoch không.
    fn iterative(&self) -> bool {
        false
    }
    /// Chạy một epoch; trả về `true` nếu mô hình đã hội tụ và không đổi nữa.
    fn step(&mut self) -> bool {
        true
    }
    /// Điểm số hiện tại của mọi điểm dữ liệu.
    fn scores(&self) -> &[f64];
    fn score(&self, p: Point) -> f64;
    fn resolution(&self) -> (usize, usize) {
        (160, 112)
    }
    /// Tính một hàng của lưới điểm số.
    fn fill_row(&mut self, g: &Grid, row: usize, out: &mut [f32]) {
        let y = g.y(row);
        for (i, o) in out.iter_mut().enumerate() {
            *o = self.score([g.x(i), y]) as f32;
        }
    }
    fn squash(&self) -> Squash;
    fn loss_kind(&self) -> LossKind;
    /// Tên và giá trị các tham số đã học.
    fn summary(&self) -> Vec<(&'static str, String)>;
    /// Giá trị hàm mục tiêu gốc và đối ngẫu, nếu mô hình giải bằng đối ngẫu.
    fn objective(&self) -> Option<[f64; 2]> {
        None
    }
    /// Điểm nằm trong hoặc trên biên (chỉ SVM).
    fn margin_points(&self) -> Vec<usize> {
        Vec::new()
    }
    /// Bán kính nhiễu quanh các điểm đó (chỉ Robust SVM).
    fn margin_radius(&self) -> f64 {
        0.0
    }
    /// Kết quả sàng lọc, với các đường cong đủ dài để phủ vùng `v`.
    fn screening(&self, _v: &View) -> Option<Screening> {
        None
    }
    fn neighbors(&self, _p: Point) -> Option<Neighbors> {
        None
    }
    fn set_k(&mut self, _k: usize) {}
    /// Độ chính xác (học, kiểm tra) theo siêu tham số chính: K của KNN, độ sâu của cây.
    fn curve(&self) -> Option<Vec<[f64; 3]>> {
        None
    }
}

/// Tạo mô hình. Cần tập học có đủ hai lớp.
pub fn build(spec: Spec, data: Arc<Plane>) -> Box<dyn Classifier> {
    match spec {
        Spec::Svm { kernel: Kernel::Linear, lambda, lr } => Box::new(linear::Linear::svm(data, lambda, lr)),
        Spec::Svm { kernel, lambda, lr } => Box::new(svm::KernelSvm::new(data, kernel, lambda, lr)),
        Spec::Robust { c, t, tol, rounds } => Box::new(robust::Robust::new(data, c, t, tol, rounds)),
        Spec::Logistic { lambda, lr } => Box::new(linear::Linear::logistic(data, lambda, lr)),
        Spec::Perceptron { lr, seed } => Box::new(linear::Linear::perceptron(data, lr, seed)),
        Spec::Knn { k, metric } => Box::new(knn::Knn::new(data, k, metric)),
        Spec::Tree { depth, min_split } => Box::new(tree::Tree::new(data, depth, min_split)),
        Spec::Bayes { smoothing } => Box::new(bayes::Bayes::new(data, smoothing)),
        Spec::Lda { shrinkage } => Box::new(lda::fit(data, shrinkage)),
    }
}

pub(crate) fn accuracy(scores: &[f64], data: &Plane, idx: &[usize]) -> f64 {
    crate::metrics::Confusion::new(scores, &data.y, idx).accuracy().unwrap_or(f64::NAN)
}

#[cfg(test)]
mod tests;
