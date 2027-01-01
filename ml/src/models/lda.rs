//! Linear Discriminant Analysis: hai lớp chung ma trận hiệp phương sai nên biên là đường thẳng.

use super::{bayes::mean_var, linear::Linear};
use crate::project::Plane;
use std::sync::Arc;

pub fn fit(data: Arc<Plane>, shrinkage: f64) -> Linear {
    let (n0, m0, _) = mean_var(&data, Some(0));
    let (n1, m1, _) = mean_var(&data, Some(1));
    let mut s = [0.0; 3]; // Sxx, Sxy, Syy gộp trong lớp
    for &i in &data.train {
        let m = if data.y[i] == 1 { m1 } else { m0 };
        let (dx, dy) = (data.p[i][0] - m[0], data.p[i][1] - m[1]);
        s[0] += dx * dx;
        s[1] += dx * dy;
        s[2] += dy * dy;
    }
    let dof = data.train.len().saturating_sub(2).max(1) as f64;
    let target = (s[0] + s[2]) / (2.0 * dof);
    let mix = |v: f64, t: f64| (1.0 - shrinkage) * v / dof + shrinkage * t;
    // Cộng một lượng rất nhỏ trên đường chéo để ma trận luôn khả nghịch.
    let ridge = 1e-6 * target + 1e-9;
    let (a, b, c) = (mix(s[0], target) + ridge, mix(s[1], 0.0), mix(s[2], target) + ridge);
    let det = a * c - b * b;
    let d = [m1[0] - m0[0], m1[1] - m0[1]];
    let w = [(c * d[0] - b * d[1]) / det, (a * d[1] - b * d[0]) / det];
    let mid = [(m0[0] + m1[0]) / 2.0, (m0[1] + m1[1]) / 2.0];
    let bias = -(w[0] * mid[0] + w[1] * mid[1]) + (n1.max(1) as f64 / n0.max(1) as f64).ln();
    Linear::fixed(data, w, bias)
}
