//! Robust SVM và sàng lọc an toàn (safe screening) cho Robust SVM.
//!
//! Mỗi mẫu có thể lệch tối đa ρ theo chuẩn Euclid. Biên đi qua gốc tọa độ: f(x) = ⟨w, x⟩.
//!
//! - Gốc: P(w) = ½‖w‖² + C·Σ max(0, 1 − yᵢ⟨w, xᵢ⟩ + ρ‖w‖)
//! - Đối ngẫu: D(α) = Σαᵢ − ½·max(0, ‖Σαᵢyᵢxᵢ‖ − ρΣαᵢ)², với 0 ≤ αᵢ ≤ C
//!
//! P lồi mạnh nên nghiệm tối ưu cách w hiện tại không quá R = √(2(P − D)). Quả cầu đó đủ để
//! kết luận chắc chắn αᵢ = 0 hoặc αᵢ = C cho nhiều mẫu trước khi giải xong.
//!
//! Sau khi sàng lọc chỉ còn phải tính trên tập F. Tại w*, mẫu thuộc R có hinge bằng 0 còn mẫu
//! thuộc S có hinge là hàm 1 − yᵢ⟨w, xᵢ⟩ + ρ‖w‖ không bị cắt, và điều đó đúng cả ở lân cận w*.
//! Thay hinge bằng hai dạng đó cho một bài toán vẫn lồi mạnh và trùng bài toán gốc quanh w*,
//! nên có cùng nghiệm. Trước khi báo hội tụ, khoảng cách đối ngẫu được tính lại trên mọi mẫu.

use super::{Classifier, Squash};
use crate::{field::{Grid, View}, metrics::LossKind, project::Plane, Point};
use std::{f64::consts::{PI, TAU}, sync::Arc};

/// Siêu tham số của các vòng sàng lọc.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rounds {
    pub max: usize,
    pub first_tol: f64,
    pub last_tol: f64,
}

/// Kết luận của việc sàng lọc về một mẫu.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Verdict {
    /// Tập F: chưa kết luận được.
    #[default]
    Free,
    /// Tập S: chắc chắn α = C.
    Bound,
    /// Tập R: chắc chắn α = 0 nên bỏ khỏi bài toán.
    Removed,
}

pub struct Screening {
    /// Theo chỉ số của mọi điểm; điểm kiểm tra luôn là `Free`.
    pub verdicts: Vec<Verdict>,
    /// Các nhánh của đường LB = 1 và UB = 1, theo tọa độ dữ liệu.
    pub curves: [Vec<Vec<Point>>; 2],
}

/// Trạng thái sau một epoch, dùng để vẽ lại quá trình giải.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Moment {
    pub epoch: usize,
    /// Tổng số lượt duyệt mẫu tính tới lúc này.
    pub visits: usize,
    pub gap: f64,
    pub w: Point,
    /// Số mẫu trong R, S, F.
    pub counts: [usize; 3],
    /// Bán kính cầu GAP nếu vừa sàng lọc ở epoch này.
    pub ball: Option<f64>,
}

/// Kết quả giải tới hội tụ.
#[derive(Clone, Debug, PartialEq)]
pub struct Solution {
    pub w: Point,
    /// P(w) của bài toán gốc trên mọi mẫu học.
    pub primal: f64,
    /// Khoảng cách đối ngẫu P(w) − D(α) lúc dừng.
    pub gap: f64,
    pub epochs: usize,
    pub visits: usize,
    pub converged: bool,
}

impl Solution {
    /// Nghiệm đúng w* chắc chắn cách `w` không quá giá trị này.
    pub fn radius(&self) -> f64 {
        (2.0 * self.gap).sqrt()
    }
}

#[derive(Clone, Copy, PartialEq)]
enum Phase {
    /// Giải cả bài toán, không sàng lọc.
    Full,
    /// Giải gần đúng trước khi sàng lọc lần `round`.
    Screen { round: usize, stall: usize },
    /// Đã sàng lọc xong, giải nốt phần còn lại.
    Polish,
}

/// Giá trị suy ra từ α: w, ‖w‖ và D(α).
struct Dual {
    w: Point,
    norm: f64,
    value: f64,
}

pub struct Robust {
    data: Arc<Plane>,
    /// yᵢxᵢ và ‖xᵢ‖ của tập học.
    q: Vec<Point>,
    len: Vec<f64>,
    c: f64,
    rho: f64,
    rho_crit: f64,
    tol: f64,
    rounds: Option<Rounds>,
    phase: Phase,
    verdicts: Vec<Verdict>,
    /// Σ yᵢxᵢ và số mẫu của tập S, đóng góp cố định với α = C.
    fixed: (Point, f64),
    /// Các mẫu còn phải tối ưu; `alpha` và `z` xếp theo thứ tự này.
    active: Vec<usize>,
    alpha: Vec<f64>,
    z: Vec<f64>,
    momentum: f64,
    lipschitz: f64,
    w: Point,
    norm: f64,
    primal: f64,
    dual: f64,
    done_rounds: usize,
    last_ball: f64,
    /// Tổng số lượt duyệt mẫu từ đầu.
    visits: usize,
    scores: Vec<f64>,
}

fn dot(a: Point, b: Point) -> f64 {
    a[0] * b[0] + a[1] * b[1]
}

impl Robust {
    /// `t` là tỉ lệ ρ/ρ_crit; từ ρ_crit trở lên thì nghiệm tối ưu là w = 0.
    pub fn new(data: Arc<Plane>, c: f64, t: f64, tol: f64, rounds: Option<Rounds>) -> Self {
        let q: Vec<Point> = data.train.iter().map(|&i| data.p[i].map(|v| v * data.sign(i))).collect();
        let n = q.len();
        let sum = q.iter().fold([0.0; 2], |s, q| [s[0] + q[0], s[1] + q[1]]);
        let rho_crit = sum[0].hypot(sum[1]) / n.max(1) as f64;
        Robust {
            len: q.iter().map(|q| q[0].hypot(q[1])).collect(),
            q,
            c,
            rho: t * rho_crit,
            rho_crit,
            tol,
            rounds,
            phase: if rounds.is_some() { Phase::Screen { round: 1, stall: 0 } } else { Phase::Full },
            verdicts: vec![Verdict::Free; n],
            fixed: ([0.0; 2], 0.0),
            active: (0..n).collect(),
            alpha: vec![0.0; n],
            z: vec![0.0; n],
            momentum: 1.0,
            lipschitz: 1.0,
            w: [0.0; 2],
            norm: 0.0,
            primal: c * n as f64,
            dual: 0.0,
            done_rounds: 0,
            last_ball: 0.0,
            visits: 0,
            scores: vec![0.0; data.p.len()],
            data,
        }
    }

    fn eval(&self, alpha: &[f64]) -> Dual {
        let (q, count) = self.fixed;
        let (mut v, mut sum) = (q.map(|q| self.c * q), self.c * count);
        for (&i, &a) in self.active.iter().zip(alpha) {
            v[0] += a * self.q[i][0];
            v[1] += a * self.q[i][1];
            sum += a;
        }
        let nv = v[0].hypot(v[1]);
        let t = (nv - self.rho * sum).max(0.0);
        let k = if nv > 1e-15 { t / nv } else { 0.0 };
        Dual { w: [k * v[0], k * v[1]], norm: k * nv, value: sum - 0.5 * t * t }
    }

    fn slack(&self, i: usize, w: Point, norm: f64) -> f64 {
        1.0 - dot(w, self.q[i]) + self.rho * norm
    }

    /// P(w) của bài toán đã thu gọn: S tính gộp, R bằng 0.
    fn reduced_primal(&self) -> f64 {
        let (q, count) = self.fixed;
        let fixed = count - dot(self.w, q) + count * self.rho * self.norm;
        self.primal_of(fixed, self.active.iter().copied())
    }

    /// P(w) của bài toán gốc trên mọi mẫu.
    fn full_primal(&self) -> f64 {
        self.primal_of(0.0, 0..self.q.len())
    }

    fn primal_of(&self, fixed: f64, idx: impl Iterator<Item = usize>) -> f64 {
        let loss: f64 = idx.map(|i| self.slack(i, self.w, self.norm).max(0.0)).sum();
        0.5 * self.norm * self.norm + self.c * (fixed + loss)
    }

    fn gap(&self) -> f64 {
        (self.primal - self.dual).max(0.0)
    }

    fn radius(&self) -> f64 {
        (2.0 * self.gap()).sqrt().max(1e-12)
    }

    /// Một bước FISTA trên bài toán đối ngẫu, bước nhảy tìm bằng quay lui.
    fn fista(&mut self) {
        let at = self.eval(&self.z);
        let grad: Vec<f64> = self.active.iter().map(|&i| self.slack(i, at.w, at.norm)).collect();
        // Chừa sai số làm tròn, nếu không bước nhảy co về 0 khi đã gần hội tụ.
        let slop = 1e-13 * (1.0 + at.value.abs());
        let mut l = (0.9 * self.lipschitz).max(1e-4);
        let mut next = vec![0.0; grad.len()];
        let mut best = None;
        for _ in 0..60 {
            let (mut lin, mut quad) = (0.0, 0.0);
            for ((n, &z), &g) in next.iter_mut().zip(&self.z).zip(&grad) {
                *n = (z + g / l).clamp(0.0, self.c);
                let d = *n - z;
                lin += g * d;
                quad += d * d;
            }
            let e = self.eval(&next);
            let ok = e.value >= at.value + lin - 0.5 * l * quad - slop;
            best = Some(e);
            if ok {
                break;
            }
            l *= 2.0;
        }
        self.lipschitz = l;
        // Đà đi ngược hướng tiến thì bắt đầu lại đà.
        let back: f64 = next.iter().zip(&self.z).zip(&self.alpha).map(|((n, z), a)| (z - n) * (n - a)).sum();
        if back > 0.0 {
            self.momentum = 1.0;
            self.z.copy_from_slice(&next);
        } else {
            let m = 0.5 * (1.0 + (1.0 + 4.0 * self.momentum * self.momentum).sqrt());
            let beta = (self.momentum - 1.0) / m;
            for ((z, &n), &a) in self.z.iter_mut().zip(&next).zip(&self.alpha) {
                *z = (n + beta * (n - a)).clamp(0.0, self.c);
            }
            self.momentum = m;
        }
        self.alpha = next;
        if let Some(e) = best {
            self.w = e.w;
            self.norm = e.norm;
            self.dual = e.value;
        }
    }

    /// Kết luận cho các mẫu còn trong F bằng hai cận của yᵢ⟨w*, xᵢ⟩ − ρ‖w*‖; trả về số mẫu vừa kết luận.
    fn screen(&mut self, r: f64) -> usize {
        let mut found = 0;
        for i in 0..self.q.len() {
            if self.verdicts[i] != Verdict::Free {
                continue;
            }
            let margin = dot(self.w, self.q[i]);
            let low = margin - self.rho * (self.norm + r) - r * self.len[i];
            let high = margin - self.rho * (self.norm - r).max(0.0) + r * self.len[i];
            if low > 1.0 {
                self.verdicts[i] = Verdict::Removed;
            } else if high < 1.0 {
                self.verdicts[i] = Verdict::Bound;
            } else {
                continue;
            }
            found += 1;
        }
        found
    }

    /// Dựng lại bài toán sau khi sàng lọc: bỏ R, gộp S vào phần cố định, giữ α đang có cho F.
    fn shrink(&mut self) {
        let old = std::mem::take(&mut self.active).into_iter().zip(std::mem::take(&mut self.alpha));
        for (i, a) in old {
            match self.verdicts[i] {
                Verdict::Removed => continue,
                Verdict::Bound => {
                    self.fixed.0[0] += self.q[i][0];
                    self.fixed.0[1] += self.q[i][1];
                    self.fixed.1 += 1.0;
                    continue;
                }
                Verdict::Free => {
                    self.active.push(i);
                    self.alpha.push(a);
                }
            }
        }
        self.z = self.alpha.clone();
        self.momentum = 1.0;
    }

    /// Một epoch, không tính điểm số để vẽ. Trả về `true` khi đã đạt khoảng cách đối ngẫu yêu cầu.
    pub fn advance(&mut self) -> bool {
        self.fista();
        self.primal = self.reduced_primal();
        self.visits += self.active.len();
        let solved = self.gap() <= self.tol;
        let (Phase::Screen { round, stall }, Some(rounds)) = (self.phase, self.rounds) else {
            return solved && self.certify();
        };
        // Mỗi vòng giải kỹ hơn vòng trước 5 lần rồi mới sàng lọc.
        let tol = (rounds.first_tol * 0.2f64.powi(round as i32)).max(rounds.last_tol);
        if self.gap() > tol * (self.primal.abs() + 1.0) {
            return false;
        }
        let floor: f64 = if round == 1 { 1e-6 } else { 1e-12 };
        self.last_ball = (2.0 * self.gap().max(floor)).sqrt();
        let found = self.screen(self.last_ball);
        self.done_rounds = round;
        if solved && self.certify() {
            return true;
        }
        let stall = if found == 0 { stall + 1 } else { 0 };
        self.phase = if stall >= 2 || round >= rounds.max {
            Phase::Polish
        } else {
            Phase::Screen { round: round + 1, stall }
        };
        if found > 0 {
            self.shrink();
        }
        false
    }

    /// Kiểm lại trên bài toán gốc: α của R bằng 0, của S bằng C nên D không đổi, chỉ cần tính P đầy đủ.
    fn certify(&mut self) -> bool {
        if self.active.len() < self.q.len() {
            self.primal = self.full_primal();
            self.visits += self.q.len();
        }
        self.gap() <= self.tol
    }

    /// Giải tới hội tụ hoặc hết `limit` epoch, gọi `watch` sau mỗi epoch.
    pub fn solve(&mut self, limit: usize, mut watch: impl FnMut(Moment)) -> Solution {
        let (mut epoch, mut converged) = (0, false);
        while epoch < limit && !converged {
            let before = self.done_rounds;
            converged = self.advance();
            epoch += 1;
            watch(Moment {
                epoch,
                visits: self.visits,
                gap: self.gap(),
                w: self.w,
                counts: [Verdict::Removed, Verdict::Bound, Verdict::Free].map(|v| self.count(v)),
                ball: (self.done_rounds > before).then_some(self.last_ball),
            });
        }
        let primal = self.full_primal();
        let gap = (primal - self.dual).max(0.0);
        Solution { w: self.w, primal, gap, epochs: epoch, visits: self.visits, converged }
    }

    fn count(&self, v: Verdict) -> usize {
        self.verdicts.iter().filter(|&&x| x == v).count()
    }

    /// Một nhánh r(φ) = c / (‖w‖cos φ + k) quanh gốc tọa độ, kèm ảnh đối xứng của nó cho lớp kia.
    fn branches(&self, c: f64, k: f64, reach: f64) -> Vec<Vec<Point>> {
        const SAMPLES: usize = 720;
        let u = self.w.map(|v| v / self.norm);
        let mut out = vec![Vec::new()];
        for s in 0..=SAMPLES {
            let (sin, cos) = (TAU * s as f64 / SAMPLES as f64 - PI).sin_cos();
            let d = self.norm * cos + k;
            if d * reach > c {
                let r = c / d;
                out.last_mut().unwrap().push([r * (cos * u[0] - sin * u[1]), r * (cos * u[1] + sin * u[0])]);
            } else if !out[out.len() - 1].is_empty() {
                out.push(Vec::new());
            }
        }
        out.retain(|l| l.len() > 1);
        let mirrored: Vec<_> = out.iter().map(|l| l.iter().map(|p| [-p[0], -p[1]]).collect()).collect();
        out.extend(mirrored);
        out
    }
}

impl Classifier for Robust {
    fn iterative(&self) -> bool {
        true
    }

    fn step(&mut self) -> bool {
        let done = self.advance();
        for (s, p) in self.scores.iter_mut().zip(&self.data.p) {
            *s = dot(self.w, *p);
        }
        done
    }

    fn scores(&self) -> &[f64] {
        &self.scores
    }

    fn score(&self, p: Point) -> f64 {
        dot(self.w, p)
    }

    fn resolution(&self) -> (usize, usize) {
        // Hàm tuyến tính nên nội suy trên lưới thưa vẫn chính xác.
        (80, 56)
    }

    fn fill_row(&mut self, g: &Grid, row: usize, out: &mut [f32]) {
        let base = self.w[1] * g.y(row);
        for (i, o) in out.iter_mut().enumerate() {
            *o = (self.w[0] * g.x(i) + base) as f32;
        }
    }

    fn squash(&self) -> Squash {
        Squash::Margin
    }

    fn loss_kind(&self) -> LossKind {
        LossKind::RobustHinge(self.rho * self.norm)
    }

    fn objective(&self) -> Option<[f64; 2]> {
        Some([self.primal, self.dual])
    }

    fn summary(&self) -> Vec<(&'static str, String)> {
        let n = self.q.len();
        let mut out = vec![
            ("w₁", format!("{:.3}", self.w[0])),
            ("w₂", format!("{:.3}", self.w[1])),
            ("Bán kính nhiễu ρ", format!("{:.3}", self.rho)),
            ("Ngưỡng ρ_crit", format!("{:.3}", self.rho_crit)),
            ("Khoảng cách đối ngẫu", format!("{:.1e}", self.gap())),
        ];
        if self.rounds.is_some() {
            out.extend([
                ("Bán kính cầu GAP", format!("{:.1e}", self.radius())),
                ("Vòng sàng lọc đã chạy", self.done_rounds.to_string()),
                ("R: đã loại (α = 0)", format!("{} / {n}", self.count(Verdict::Removed))),
                ("S: chắc chắn α = C", format!("{} / {n}", self.count(Verdict::Bound))),
                ("F: chưa kết luận", format!("{} / {n}", self.count(Verdict::Free))),
            ]);
        } else {
            out.push(("Vectơ hỗ trợ", format!("{} / {n}", self.margin_points().len())));
        }
        out
    }

    /// Mẫu có vòng tròn nhiễu chạm hoặc vượt lề của lớp mình.
    fn margin_points(&self) -> Vec<usize> {
        if self.rounds.is_some() || self.norm < 1e-9 {
            return Vec::new();
        }
        let hit = |i: &usize| self.slack(*i, self.w, self.norm) >= -1e-3;
        (0..self.q.len()).filter(hit).map(|i| self.data.train[i]).collect()
    }

    fn margin_radius(&self) -> f64 {
        self.rho
    }

    fn screening(&self, v: &View) -> Option<Screening> {
        self.rounds?;
        let mut verdicts = vec![Verdict::Free; self.data.p.len()];
        for (&i, &s) in self.data.train.iter().zip(&self.verdicts) {
            verdicts[i] = s;
        }
        let mut curves = [Vec::new(), Vec::new()];
        if self.norm > 1e-9 {
            let r = self.radius();
            let reach = 4.0 * v.x0.abs().max(v.x1.abs()).hypot(v.y0.abs().max(v.y1.abs()));
            if self.norm > r {
                curves[0] = self.branches(1.0 + self.rho * (self.norm + r), -r, reach);
            }
            curves[1] = self.branches(1.0 + self.rho * (self.norm - r).max(0.0), r, reach);
        }
        Some(Screening { verdicts, curves })
    }
}
