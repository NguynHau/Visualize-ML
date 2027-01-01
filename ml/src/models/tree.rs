//! Cây quyết định CART với độ vẩn đục Gini.

use super::{accuracy, Classifier, Squash};
use crate::{metrics::LossKind, project::Plane, Point};
use std::sync::Arc;

pub const DEPTH_MAX: usize = 15;

enum Node {
    Leaf(f64),
    Split { axis: usize, at: f64, kids: Box<[Node; 2]> },
}

/// Gini nhân với số điểm: 2·a·b/(a + b).
fn impurity(a: f64, b: f64) -> f64 {
    if a + b > 0.0 { 2.0 * a * b / (a + b) } else { 0.0 }
}

fn grow(data: &Plane, idx: &mut [usize], depth: usize, min_split: usize) -> Node {
    let n = idx.len() as f64;
    let ones = idx.iter().filter(|&&i| data.y[i] == 1).count() as f64;
    let leaf = Node::Leaf(if n > 0.0 { ones / n } else { 0.5 });
    if depth == 0 || idx.len() < min_split.max(2) || ones == 0.0 || ones == n {
        return leaf;
    }
    let mut best: Option<(f64, usize, f64)> = None;
    for axis in 0..2 {
        idx.sort_unstable_by(|&a, &b| data.p[a][axis].total_cmp(&data.p[b][axis]));
        let mut left = [0.0; 2];
        for k in 0..idx.len() - 1 {
            left[data.y[idx[k]] as usize] += 1.0;
            let (u, v) = (data.p[idx[k]][axis], data.p[idx[k + 1]][axis]);
            if u == v {
                continue;
            }
            let cost = impurity(left[0], left[1]) + impurity(n - ones - left[0], ones - left[1]);
            if best.is_none_or(|b| cost < b.0 - 1e-12) {
                best = Some((cost, axis, (u + v) / 2.0));
            }
        }
    }
    // Vẫn chia khi bước này chưa giảm Gini: bài toán kiểu XOR cần hai lần chia mới thấy lợi.
    let Some((_, axis, at)) = best else { return leaf };
    idx.sort_unstable_by_key(|&i| data.p[i][axis] > at);
    let cut = idx.iter().filter(|&&i| data.p[i][axis] <= at).count();
    if cut == 0 || cut == idx.len() {
        return leaf;
    }
    let (l, r) = idx.split_at_mut(cut);
    let kids = Box::new([grow(data, l, depth - 1, min_split), grow(data, r, depth - 1, min_split)]);
    Node::Split { axis, at, kids }
}

impl Node {
    fn prob(&self, p: Point) -> f64 {
        match self {
            Node::Leaf(v) => *v,
            Node::Split { axis, at, kids } => kids[(p[*axis] > *at) as usize].prob(p),
        }
    }
    fn leaves(&self) -> usize {
        match self {
            Node::Leaf(_) => 1,
            Node::Split { kids, .. } => kids[0].leaves() + kids[1].leaves(),
        }
    }
    fn depth(&self) -> usize {
        match self {
            Node::Leaf(_) => 0,
            Node::Split { kids, .. } => 1 + kids[0].depth().max(kids[1].depth()),
        }
    }
}

pub struct Tree {
    data: Arc<Plane>,
    root: Node,
    min_split: usize,
    scores: Vec<f64>,
}

impl Tree {
    pub fn new(data: Arc<Plane>, depth: usize, min_split: usize) -> Self {
        let root = grow(&data, &mut data.train.clone(), depth, min_split);
        let scores = data.p.iter().map(|&p| 2.0 * root.prob(p) - 1.0).collect();
        Tree { data, root, min_split, scores }
    }
}

impl Classifier for Tree {
    fn scores(&self) -> &[f64] {
        &self.scores
    }
    fn score(&self, p: Point) -> f64 {
        2.0 * self.root.prob(p) - 1.0
    }
    fn resolution(&self) -> (usize, usize) {
        (400, 280)
    }
    fn squash(&self) -> Squash {
        Squash::Margin
    }
    fn loss_kind(&self) -> LossKind {
        LossKind::ZeroOne
    }
    fn summary(&self) -> Vec<(&'static str, String)> {
        vec![("Độ sâu thực tế", self.root.depth().to_string()), ("Số lá", self.root.leaves().to_string())]
    }
    fn curve(&self) -> Option<Vec<[f64; 3]>> {
        Some(
            (1..=DEPTH_MAX)
                .map(|d| {
                    let t = Tree::new(self.data.clone(), d, self.min_split);
                    let acc = |idx: &[usize]| accuracy(&t.scores, &self.data, idx);
                    [d as f64, acc(&self.data.train), acc(&self.data.test)]
                })
                .collect(),
        )
    }
}
