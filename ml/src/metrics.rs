//! Chỉ số đánh giá. Mọi chỉ số đều tính từ điểm số và cùng một quy tắc `score > 0`.

#[derive(Clone, Copy, Debug, PartialEq)]
pub enum LossKind {
    Hinge,
    /// Hinge của trường hợp nhiễu xấu nhất; số kèm theo là ρ‖w‖.
    RobustHinge(f64),
    Log,
    ZeroOne,
}

impl LossKind {
    pub fn name(self) -> &'static str {
        match self {
            LossKind::Hinge => "Hinge loss",
            LossKind::RobustHinge(_) => "Robust hinge loss",
            LossKind::Log => "Log loss",
            LossKind::ZeroOne => "Tỉ lệ sai",
        }
    }
}

/// ln(1 + eᶻ), không tràn số với z lớn.
pub fn softplus(z: f64) -> f64 {
    z.max(0.0) + (-z.abs()).exp().ln_1p()
}

pub fn sigmoid(z: f64) -> f64 {
    1.0 / (1.0 + (-z).exp())
}

/// Mất mát trung bình trên các điểm `idx` (không gồm thành phần điều chuẩn).
pub fn loss(kind: LossKind, scores: &[f64], y: &[u8], idx: &[usize]) -> f64 {
    let sum: f64 = idx
        .iter()
        .map(|&i| {
            let m = if y[i] == 1 { scores[i] } else { -scores[i] };
            match kind {
                LossKind::Hinge => (1.0 - m).max(0.0),
                LossKind::RobustHinge(pad) => (1.0 - m + pad).max(0.0),
                LossKind::Log => softplus(-m),
                LossKind::ZeroOne => ((scores[i] > 0.0) != (y[i] == 1)) as u8 as f64,
            }
        })
        .sum();
    sum / idx.len().max(1) as f64
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Confusion {
    pub tp: usize,
    pub fp: usize,
    pub tn: usize,
    pub fn_: usize,
}

fn ratio(a: usize, b: usize) -> Option<f64> {
    (b > 0).then_some(a as f64 / b as f64)
}

impl Confusion {
    pub fn new(scores: &[f64], y: &[u8], idx: &[usize]) -> Self {
        let mut c = Confusion::default();
        for &i in idx {
            match (y[i] == 1, scores[i] > 0.0) {
                (true, true) => c.tp += 1,
                (false, true) => c.fp += 1,
                (false, false) => c.tn += 1,
                (true, false) => c.fn_ += 1,
            }
        }
        c
    }
    pub fn total(&self) -> usize {
        self.tp + self.fp + self.tn + self.fn_
    }
    pub fn accuracy(&self) -> Option<f64> {
        ratio(self.tp + self.tn, self.total())
    }
    pub fn precision(&self) -> Option<f64> {
        ratio(self.tp, self.tp + self.fp)
    }
    pub fn recall(&self) -> Option<f64> {
        ratio(self.tp, self.tp + self.fn_)
    }
    pub fn f1(&self) -> Option<f64> {
        ratio(2 * self.tp, 2 * self.tp + self.fp + self.fn_)
    }
}

/// Đường ROC (FPR, TPR) và diện tích dưới đường. Điểm số bằng nhau được gộp thành một bước.
pub fn roc(scores: &[f64], y: &[u8], idx: &[usize]) -> Option<(Vec<[f64; 2]>, f64)> {
    let pos = idx.iter().filter(|&&i| y[i] == 1).count();
    let neg = idx.len() - pos;
    if pos == 0 || neg == 0 {
        return None;
    }
    let mut order = idx.to_vec();
    order.sort_by(|&a, &b| scores[b].total_cmp(&scores[a]));
    let mut pts = vec![[0.0, 0.0]];
    let (mut tp, mut fp, mut auc) = (0usize, 0usize, 0.0);
    let mut k = 0;
    while k < order.len() {
        let s = scores[order[k]];
        while k < order.len() && scores[order[k]] == s {
            if y[order[k]] == 1 { tp += 1 } else { fp += 1 }
            k += 1;
        }
        let q = [fp as f64 / neg as f64, tp as f64 / pos as f64];
        let p = pts[pts.len() - 1];
        auc += (q[0] - p[0]) * (q[1] + p[1]) / 2.0;
        pts.push(q);
    }
    Some((pts, auc))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn confusion_counts() {
        let c = Confusion::new(&[1.0, 2.0, -1.0, 0.0], &[1, 0, 1, 0], &[0, 1, 2, 3]);
        assert_eq!(c, Confusion { tp: 1, fp: 1, tn: 1, fn_: 1 });
        assert_eq!(c.f1(), Some(0.5));
        assert_eq!(Confusion::default().precision(), None);
    }

    #[test]
    fn auc_perfect_random_and_ties() {
        let y = [0, 0, 1, 1];
        let all = [0, 1, 2, 3];
        assert_eq!(roc(&[0.1, 0.2, 0.3, 0.4], &y, &all).unwrap().1, 1.0);
        assert_eq!(roc(&[1.0; 4], &y, &all).unwrap().1, 0.5);
        assert_eq!(roc(&[0.1, 0.4, 0.35, 0.8], &y, &all).unwrap().1, 0.75);
        assert!(roc(&[1.0; 4], &y, &[0, 1]).is_none());
    }

    #[test]
    fn log_loss_does_not_overflow() {
        let l = loss(LossKind::Log, &[1e4, -1e4], &[0, 1], &[0, 1]);
        assert!((l - 1e4).abs() < 1e-6);
        assert!((loss(LossKind::Log, &[0.0], &[1], &[0]) - 2f64.ln()).abs() < 1e-12);
    }
}
