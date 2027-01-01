//! Thử các đường phân loại đã học với nhiễu ngẫu nhiên trên tập kiểm tra.
//!
//! Mỗi lượt cộng vào từng điểm một độ lệch Gauss N(0, σ²) trên mỗi trục rồi tính lại chỉ số.
//! Mọi mô hình nhận đúng cùng một bộ nhiễu nên chênh lệch giữa chúng không do may rủi của lượt thử.

use crate::{
    metrics::{roc, Confusion},
    project::Plane,
    rng::Rng,
    Point,
};

/// Trung bình và độ lệch chuẩn qua các lượt thử; NaN nếu chỉ số không xác định.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Stat {
    pub mean: f64,
    pub sd: f64,
}

impl Stat {
    fn new(v: &[f64]) -> Self {
        let n = v.len() as f64;
        let mean = v.iter().sum::<f64>() / n;
        let var = v.iter().map(|x| (x - mean).powi(2)).sum::<f64>() / (n - 1.0).max(1.0);
        Stat { mean, sd: var.sqrt() }
    }
}

/// Accuracy, F1, AUC của từng mô hình và chênh lệch giữa mô hình cuối với mô hình đầu.
#[derive(Clone, Debug, PartialEq)]
pub struct Stress {
    pub models: Vec<[Stat; 3]>,
    pub diff: [Stat; 3],
}

/// Độ lệch chuẩn trung bình trên mỗi trục của tập học, làm đơn vị cho độ mạnh của nhiễu.
pub fn spread(plane: &Plane) -> f64 {
    let n = plane.train.len().max(1) as f64;
    let var = [0, 1].map(|k| {
        let values = || plane.train.iter().map(|&i| plane.p[i][k]);
        let mean = values().sum::<f64>() / n;
        values().map(|v| (v - mean).powi(2)).sum::<f64>() / n
    });
    ((var[0] + var[1]) / 2.0).sqrt()
}

/// Số lượt thử: tập càng nhỏ thì kết quả mỗi lượt càng dao động nên cần nhiều lượt hơn.
pub fn draws(plane: &Plane) -> usize {
    (40_000 / set(plane).len().max(1)).clamp(30, 200)
}

fn set(plane: &Plane) -> &[usize] {
    if plane.test.is_empty() { &plane.train } else { &plane.test }
}

/// Thử các mô hình f(x) = ⟨w, x⟩ với nhiễu có độ lệch chuẩn `sigma`.
pub fn stress(weights: &[Point], plane: &Plane, sigma: f64, draws: usize, seed: u64) -> Stress {
    let set = set(plane);
    let y: Vec<u8> = set.iter().map(|&i| plane.y[i]).collect();
    let all: Vec<usize> = (0..set.len()).collect();
    let mut runs = vec![[const { Vec::new() }; 3]; weights.len()];
    let mut rng = Rng::new(seed);
    for _ in 0..if sigma == 0.0 { 1 } else { draws } {
        let moved: Vec<Point> =
            set.iter().map(|&i| plane.p[i].map(|v| v + sigma * rng.normal())).collect();
        for (w, out) in weights.iter().zip(&mut runs) {
            let scores: Vec<f64> = moved.iter().map(|p| w[0] * p[0] + w[1] * p[1]).collect();
            let c = Confusion::new(&scores, &y, &all);
            let values = [c.accuracy(), c.f1(), roc(&scores, &y, &all).map(|r| r.1)];
            for (line, v) in out.iter_mut().zip(values) {
                line.push(v.unwrap_or(f64::NAN));
            }
        }
    }
    let diff = [0, 1, 2].map(|k| match (runs.first(), runs.last()) {
        (Some(a), Some(b)) => Stat::new(&a[k].iter().zip(&b[k]).map(|(a, b)| b - a).collect::<Vec<_>>()),
        _ => Stat { mean: f64::NAN, sd: f64::NAN },
    });
    Stress { models: runs.iter().map(|r| [0, 1, 2].map(|k| Stat::new(&r[k]))).collect(), diff }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Lớp A quanh (−1, 0), lớp B quanh (1, 0); một nửa để kiểm tra.
    fn plane(n: usize) -> Plane {
        let y: Vec<u8> = (0..n).map(|i| (i % 2) as u8).collect();
        let p = y.iter().map(|&c| [if c == 1 { 1.0 } else { -1.0 }, 0.0]).collect();
        let test: Vec<bool> = (0..n).map(|i| i % 4 < 2).collect();
        Plane::new(p, y, &test)
    }

    #[test]
    fn no_noise_gives_the_clean_metrics() {
        let s = stress(&[[1.0, 0.0], [-1.0, 0.0]], &plane(40), 0.0, 50, 1);
        assert_eq!(s.models[0].map(|m| m.mean), [1.0; 3]);
        assert_eq!(s.models[1].map(|m| m.mean), [0.0; 3]);
        assert!(s.models.iter().flatten().all(|m| m.sd == 0.0));
        assert_eq!(s.diff[0].mean, -1.0);
    }

    #[test]
    fn accuracy_matches_the_gaussian_formula() {
        // P(1 + σg > 0) với σ = 1 là Φ(1) ≈ 0,8413.
        let s = stress(&[[1.0, 0.0]], &plane(800), 1.0, 200, 7);
        assert!((s.models[0][0].mean - 0.8413).abs() < 0.005, "{:?}", s.models[0][0]);
    }

    #[test]
    fn models_share_the_same_noise() {
        // Độ lớn của w không ảnh hưởng tới dự đoán nên hai mô hình phải trùng nhau ở mọi lượt.
        let s = stress(&[[1.0, 0.5], [3.0, 1.5]], &plane(80), 0.8, 60, 3);
        assert_eq!(s.diff.map(|d| (d.mean, d.sd)), [(0.0, 0.0); 3]);
        assert!(s.models[0][0].sd > 0.0);
    }
}
