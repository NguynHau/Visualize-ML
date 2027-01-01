//! K láng giềng gần nhất. Với mỗi điểm và mỗi ô lưới, bảng phiếu cộng dồn được lưu sẵn cho
//! mọi K, nên đổi K chỉ là đọc bảng chứ không phải tìm lại láng giềng.

use super::{accuracy, Classifier, Neighbors, Squash};
use crate::{field::Grid, metrics::LossKind, project::Plane, Point};
use std::sync::Arc;

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Metric {
    Euclidean,
    Manhattan,
}

impl Metric {
    fn dist(self, a: Point, b: Point) -> f32 {
        let (dx, dy) = ((a[0] - b[0]).abs(), (a[1] - b[1]).abs());
        match self {
            // So sánh bình phương cho cùng thứ tự mà không cần căn.
            Metric::Euclidean => (dx * dx + dy * dy) as f32,
            Metric::Manhattan => (dx + dy) as f32,
        }
    }
}

pub const K_MAX: usize = 99;

pub struct Knn {
    data: Arc<Plane>,
    metric: Metric,
    k: usize,
    k_max: usize,
    /// `votes[i * k_max + k - 1]`: số phiếu B trừ số phiếu A của k láng giềng gần nhất.
    votes: Vec<i8>,
    grid: Option<(Grid, Vec<i8>, Vec<bool>)>,
    scores: Vec<f64>,
}

fn nearest(data: &Plane, metric: Metric, p: Point, k: usize, buf: &mut Vec<(f32, u32)>) {
    buf.clear();
    buf.extend(data.train.iter().map(|&i| (metric.dist(p, data.p[i]), i as u32)));
    let order = |a: &(f32, u32), b: &(f32, u32)| a.0.total_cmp(&b.0).then(a.1.cmp(&b.1));
    if k < buf.len() {
        buf.select_nth_unstable_by(k - 1, order);
        buf.truncate(k);
    }
    buf.sort_unstable_by(order);
}

fn tally(data: &Plane, buf: &[(f32, u32)], out: &mut [i8]) {
    let mut sum = 0;
    for (o, &(_, i)) in out.iter_mut().zip(buf) {
        sum += if data.y[i as usize] == 1 { 1 } else { -1 };
        *o = sum;
    }
}

impl Knn {
    pub fn new(data: Arc<Plane>, k: usize, metric: Metric) -> Self {
        let m = data.train.len().min(K_MAX);
        // K lẻ nên hai lớp không bao giờ hòa phiếu.
        let k_max = if m % 2 == 0 { m.saturating_sub(1).max(1) } else { m };
        let mut votes = vec![0; data.p.len() * k_max];
        let mut buf = Vec::new();
        for (p, row) in data.p.iter().zip(votes.chunks_mut(k_max)) {
            nearest(&data, metric, *p, k_max, &mut buf);
            tally(&data, &buf, row);
        }
        let mut knn =
            Knn { scores: vec![0.0; data.p.len()], data, metric, k: 1, k_max, votes, grid: None };
        knn.set_k(k);
        knn
    }

    fn scores_at(&self, k: usize) -> Vec<f64> {
        self.votes.chunks(self.k_max).map(|v| v[k - 1] as f64 / k as f64).collect()
    }
}

impl Classifier for Knn {
    fn scores(&self) -> &[f64] {
        &self.scores
    }

    fn score(&self, p: Point) -> f64 {
        let mut buf = Vec::new();
        nearest(&self.data, self.metric, p, self.k, &mut buf);
        let votes: i32 = buf.iter().map(|&(_, i)| if self.data.y[i as usize] == 1 { 1 } else { -1 }).sum();
        votes as f64 / self.k as f64
    }

    fn resolution(&self) -> (usize, usize) {
        (200, 140)
    }

    fn fill_row(&mut self, g: &Grid, row: usize, out: &mut [f32]) {
        let k_max = self.k_max;
        if self.grid.as_ref().map(|c| c.0) != Some(*g) {
            self.grid = Some((*g, vec![0; g.w * g.h * k_max], vec![false; g.h]));
        }
        let (_, table, ready) = self.grid.as_mut().unwrap();
        let cells = &mut table[row * g.w * k_max..(row + 1) * g.w * k_max];
        if !ready[row] {
            let mut buf = Vec::new();
            for (i, cell) in cells.chunks_mut(k_max).enumerate() {
                nearest(&self.data, self.metric, [g.x(i), g.y(row)], k_max, &mut buf);
                tally(&self.data, &buf, cell);
            }
            ready[row] = true;
        }
        for (o, cell) in out.iter_mut().zip(cells.chunks(k_max)) {
            *o = cell[self.k - 1] as f32 / self.k as f32;
        }
    }

    fn squash(&self) -> Squash {
        Squash::Margin
    }

    fn loss_kind(&self) -> LossKind {
        LossKind::ZeroOne
    }

    fn summary(&self) -> Vec<(&'static str, String)> {
        vec![("K", self.k.to_string()), ("Điểm đã ghi nhớ", self.data.train.len().to_string())]
    }

    fn neighbors(&self, p: Point) -> Option<Neighbors> {
        let mut buf = Vec::new();
        nearest(&self.data, self.metric, p, self.k, &mut buf);
        let far = buf.last().map_or(0.0, |v| v.0 as f64);
        Some(Neighbors {
            indices: buf.iter().map(|v| v.1 as usize).collect(),
            radius: if self.metric == Metric::Euclidean { far.sqrt() } else { far },
            metric: self.metric,
        })
    }

    fn set_k(&mut self, k: usize) {
        self.k = (k.max(1) - (k.max(1) + 1) % 2).clamp(1, self.k_max);
        self.scores = self.scores_at(self.k);
    }

    fn curve(&self) -> Option<Vec<[f64; 3]>> {
        Some(
            (1..=self.k_max)
                .step_by(2)
                .map(|k| {
                    let s = self.scores_at(k);
                    [k as f64, accuracy(&s, &self.data, &self.data.train), accuracy(&s, &self.data, &self.data.test)]
                })
                .collect(),
        )
    }
}
