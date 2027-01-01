//! Lưới điểm số phủ kín vùng vẽ và đường đồng mức (marching squares).

#[derive(Clone, Copy, Debug, PartialEq)]
pub struct View {
    pub x0: f64,
    pub x1: f64,
    pub y0: f64,
    pub y1: f64,
}

/// Lưới `w` × `h` nút; hàng 0 nằm ở mép trên của vùng vẽ.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Grid {
    pub w: usize,
    pub h: usize,
    pub view: View,
}

impl Grid {
    pub fn x(&self, i: usize) -> f64 {
        self.view.x0 + (self.view.x1 - self.view.x0) * i as f64 / (self.w - 1) as f64
    }
    pub fn y(&self, j: usize) -> f64 {
        self.view.y1 - (self.view.y1 - self.view.y0) * j as f64 / (self.h - 1) as f64
    }
}

/// Các đoạn thẳng [x1, y1, x2, y2] của đường `value = level`, theo tọa độ nút lưới.
/// Dùng quy tắc `value > level` nên không sót khi giá trị đúng bằng mức.
pub fn contour(f: &[f32], w: usize, h: usize, level: f32) -> Vec<[f32; 4]> {
    let mut out = Vec::new();
    for j in 0..h - 1 {
        for i in 0..w - 1 {
            let (a, b) = (f[j * w + i] - level, f[j * w + i + 1] - level);
            let (d, c) = (f[(j + 1) * w + i] - level, f[(j + 1) * w + i + 1] - level);
            let code = (a > 0.0) as u8 | ((b > 0.0) as u8) << 1 | ((c > 0.0) as u8) << 2 | ((d > 0.0) as u8) << 3;
            if code == 0 || code == 15 {
                continue;
            }
            let (x, y) = (i as f32, j as f32);
            let cut = |p: f32, q: f32| (p / (p - q)).clamp(0.0, 1.0);
            let top = || [x + cut(a, b), y];
            let right = || [x + 1.0, y + cut(b, c)];
            let bottom = || [x + cut(d, c), y + 1.0];
            let left = || [x, y + cut(a, d)];
            let mut line = |p: [f32; 2], q: [f32; 2]| out.push([p[0], p[1], q[0], q[1]]);
            match code {
                1 | 14 => line(left(), top()),
                2 | 13 => line(top(), right()),
                4 | 11 => line(right(), bottom()),
                8 | 7 => line(bottom(), left()),
                3 | 12 => line(left(), right()),
                6 | 9 => line(top(), bottom()),
                // Hai góc chéo cùng dấu: giá trị ở tâm quyết định cách nối.
                5 | 10 => {
                    if (a + b + c + d > 0.0) == (code == 5) {
                        line(top(), right());
                        line(bottom(), left());
                    } else {
                        line(left(), top());
                        line(right(), bottom());
                    }
                }
                _ => unreachable!(),
            }
        }
    }
    out
}

/// Nối các đoạn rời thành đường liền để nét đứt được vẽ đều.
/// Hai ô kề nhau tính cùng một giao điểm bằng cùng phép tính nên so sánh bằng được.
pub fn polylines(segments: &[[f32; 4]]) -> Vec<Vec<[f32; 2]>> {
    use std::collections::{HashMap, VecDeque};
    let key = |p: [f32; 2]| (p[0].to_bits(), p[1].to_bits());
    let ends = |s: &[f32; 4]| [[s[0], s[1]], [s[2], s[3]]];
    let mut at: HashMap<(u32, u32), Vec<usize>> = HashMap::new();
    for (i, s) in segments.iter().enumerate() {
        for p in ends(s) {
            at.entry(key(p)).or_default().push(i);
        }
    }
    let mut used = vec![false; segments.len()];
    let mut out = Vec::new();
    for i in 0..segments.len() {
        if used[i] {
            continue;
        }
        used[i] = true;
        let [a, b] = ends(&segments[i]);
        let mut line = VecDeque::from([a, b]);
        for front in [false, true] {
            loop {
                let tip = if front { line[0] } else { line[line.len() - 1] };
                let Some(&next) = at[&key(tip)].iter().find(|&&j| !used[j]) else { break };
                used[next] = true;
                let [p, q] = ends(&segments[next]);
                let far = if key(p) == key(tip) { q } else { p };
                if front { line.push_front(far) } else { line.push_back(far) }
            }
        }
        out.push(line.into());
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn contour_of_circle_has_right_length() {
        let (w, h) = (101, 101);
        let f: Vec<f32> = (0..w * h)
            .map(|k| ((k % w) as f32 - 50.0).powi(2) + ((k / w) as f32 - 50.0).powi(2))
            .collect();
        // Bán kính không nguyên để đường tròn không đi đúng qua nút lưới.
        let len: f32 = contour(&f, w, h, 905.3).iter().map(|s| (s[0] - s[2]).hypot(s[1] - s[3])).sum();
        let lines = polylines(&contour(&f, w, h, 905.3));
        assert_eq!(lines.len(), 1);
        assert_eq!(lines[0].first(), lines[0].last());
        assert!((len - 2.0 * std::f32::consts::PI * 905.3f32.sqrt()).abs() < 0.5, "{len}");
    }

    #[test]
    fn contour_survives_exact_level() {
        let f = [-1.0, 0.0, 1.0, -1.0, 0.0, 1.0];
        assert_eq!(contour(&f, 3, 2, 0.0), [[1.0, 0.0, 1.0, 1.0]]);
        assert!(contour(&[0.0; 6], 3, 2, 0.0).is_empty());
    }
}
