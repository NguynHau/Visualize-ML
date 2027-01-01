//! Chọn lớp, chia tập học và tập kiểm tra, rồi đưa dữ liệu về mặt phẳng 2D.

use crate::{data::Dataset, rng::Rng, Point};

/// Dữ liệu 2D mà mọi mô hình học trên đó.
#[derive(Clone, Debug, Default)]
pub struct Plane {
    pub p: Vec<Point>,
    pub y: Vec<u8>,
    pub train: Vec<usize>,
    pub test: Vec<usize>,
}

impl Plane {
    pub fn new(p: Vec<Point>, y: Vec<u8>, is_test: &[bool]) -> Self {
        let (test, train) = (0..p.len()).partition(|&i| is_test[i]);
        Plane { p, y, train, test }
    }
    /// Nhãn dạng -1 / +1.
    pub fn sign(&self, i: usize) -> f64 {
        if self.y[i] == 1 { 1.0 } else { -1.0 }
    }
    pub fn both_classes_in_train(&self) -> bool {
        let ones = self.train.iter().filter(|&&i| self.y[i] == 1).count();
        ones > 0 && ones < self.train.len()
    }
    /// Trung bình |x|² trên tập học, dùng để chuẩn hóa bước học.
    pub fn mean_sq(&self) -> f64 {
        let s: f64 = self.train.iter().map(|&i| self.p[i][0].powi(2) + self.p[i][1].powi(2)).sum();
        s / self.train.len().max(1) as f64
    }
}

/// Giữ lại các dòng thuộc bài toán "lớp B so với lớp A"; `a = None` là mọi lớp còn lại.
pub fn select(ds: &Dataset, a: Option<usize>, b: usize) -> (Vec<usize>, Vec<u8>) {
    (0..ds.len())
        .filter_map(|i| match ds.y[i] {
            c if c == b => Some((i, 1)),
            c if a.is_none() || a == Some(c) => Some((i, 0)),
            _ => None,
        })
        .unzip()
}

/// Chia phân tầng: mỗi lớp góp cùng tỉ lệ và luôn còn ít nhất một điểm để học.
pub fn split(y: &[u8], fraction: f64, seed: u64) -> Vec<bool> {
    let mut rng = Rng::new(seed ^ 0x5EED);
    let mut is_test = vec![false; y.len()];
    for c in 0..2 {
        let mut idx: Vec<usize> = (0..y.len()).filter(|&i| y[i] == c).collect();
        rng.shuffle(&mut idx);
        let n = ((idx.len() as f64 * fraction).round() as usize).min(idx.len().saturating_sub(1));
        for &i in &idx[..n] {
            is_test[i] = true;
        }
    }
    is_test
}

/// Trị riêng và vector riêng của ma trận đối xứng n×n (Jacobi), xếp giảm dần.
/// Mỗi vector là một phần tử trong kết quả; dấu được cố định để ảnh không tự lật.
pub fn eigen_symmetric(mut a: Vec<f64>, n: usize) -> (Vec<f64>, Vec<Vec<f64>>) {
    let mut v = vec![0.0; n * n];
    for i in 0..n {
        v[i * n + i] = 1.0;
    }
    let total: f64 = a.iter().map(|x| x * x).sum();
    for _ in 0..60 {
        let off: f64 = (0..n).flat_map(|i| (0..i).map(move |j| (i, j))).map(|(i, j)| a[i * n + j].powi(2)).sum();
        if off <= 1e-22 * total {
            break;
        }
        for p in 0..n {
            for q in p + 1..n {
                let apq = a[p * n + q];
                if apq == 0.0 {
                    continue;
                }
                let theta = (a[q * n + q] - a[p * n + p]) / (2.0 * apq);
                let t = (if theta >= 0.0 { 1.0 } else { -1.0 }) / (theta.abs() + (theta * theta + 1.0).sqrt());
                let c = 1.0 / (t * t + 1.0).sqrt();
                let s = t * c;
                for k in 0..n {
                    let (x, y) = (a[k * n + p], a[k * n + q]);
                    a[k * n + p] = c * x - s * y;
                    a[k * n + q] = s * x + c * y;
                }
                for k in 0..n {
                    let (x, y) = (a[p * n + k], a[q * n + k]);
                    a[p * n + k] = c * x - s * y;
                    a[q * n + k] = s * x + c * y;
                    let (x, y) = (v[p * n + k], v[q * n + k]);
                    v[p * n + k] = c * x - s * y;
                    v[q * n + k] = s * x + c * y;
                }
            }
        }
    }
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_by(|&i, &j| a[j * n + j].total_cmp(&a[i * n + i]));
    let values = order.iter().map(|&i| a[i * n + i].max(0.0)).collect();
    let vectors = order
        .iter()
        .map(|&i| {
            let row = &v[i * n..(i + 1) * n];
            let big = row.iter().cloned().fold(0.0, |m: f64, x| if x.abs() > m.abs() + 1e-12 { x } else { m });
            let s = if big < 0.0 { -1.0 } else { 1.0 };
            row.iter().map(|x| x * s).collect()
        })
        .collect();
    (values, vectors)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Method {
    /// Dữ liệu vốn đã hai chiều: giữ nguyên tọa độ.
    Identity,
    Pca,
    Features,
}

#[derive(Clone, Debug, Default)]
pub struct Projected {
    pub p: Vec<Point>,
    /// Tỉ lệ phương sai từng thành phần chính; rỗng nếu không dùng PCA.
    pub explained: Vec<f64>,
}

fn standardize(col: &mut [f64], is_test: &[bool]) {
    let (mean, std) = mean_std(col, is_test);
    for v in col {
        *v = (*v - mean) / std;
    }
}

/// Trung bình và độ lệch chuẩn chỉ tính trên tập học; cột hằng có độ lệch 1.
fn mean_std(col: &[f64], is_test: &[bool]) -> (f64, f64) {
    let train = || col.iter().zip(is_test).filter(|(_, t)| !**t).map(|(v, _)| *v);
    let n = train().count().max(1) as f64;
    let mean = train().sum::<f64>() / n;
    let var = train().map(|v| (v - mean).powi(2)).sum::<f64>() / n;
    (mean, if var.sqrt() > 1e-12 { var.sqrt() } else { 1.0 })
}

/// Chiếu các dòng `rows` về hai trục `axes`. Mọi tham số chỉ ước lượng từ tập học.
pub fn project(
    ds: &Dataset,
    rows: &[usize],
    is_test: &[bool],
    method: Method,
    scale: bool,
    axes: [usize; 2],
) -> Projected {
    let d = ds.dims();
    let column = |j: usize| -> Vec<f64> { rows.iter().map(|&i| ds.row(i)[j.min(d - 1)]).collect() };
    let (mut u, mut v, explained) = match method {
        Method::Identity => {
            let (u, v) = (column(0), if d > 1 { column(1) } else { vec![0.0; rows.len()] });
            let p = u.into_iter().zip(v).map(|(a, b)| [a, b]).collect();
            return Projected { p, explained: Vec::new() };
        }
        Method::Features => (column(axes[0]), column(axes[1]), Vec::new()),
        Method::Pca => {
            let mut cols: Vec<Vec<f64>> = (0..d).map(column).collect();
            for c in &mut cols {
                let (mean, std) = mean_std(c, is_test);
                let k = if scale { std } else { 1.0 };
                c.iter_mut().for_each(|v| *v = (*v - mean) / k);
            }
            let train: Vec<usize> = (0..rows.len()).filter(|&i| !is_test[i]).collect();
            let mut cov = vec![0.0; d * d];
            for i in 0..d {
                for j in 0..=i {
                    let s: f64 = train.iter().map(|&k| cols[i][k] * cols[j][k]).sum();
                    let c = s / (train.len().max(2) - 1) as f64;
                    cov[i * d + j] = c;
                    cov[j * d + i] = c;
                }
            }
            let (values, vectors) = eigen_symmetric(cov, d);
            let total: f64 = values.iter().sum::<f64>().max(1e-300);
            let score = |k: usize| -> Vec<f64> {
                match vectors.get(k) {
                    Some(w) => (0..rows.len()).map(|i| (0..d).map(|j| w[j] * cols[j][i]).sum()).collect(),
                    None => vec![0.0; rows.len()],
                }
            };
            (score(axes[0]), score(axes[1]), values.iter().map(|v| v / total).collect())
        }
    };
    // Hai trục về cùng thang đo để bước học và khoảng cách có ý nghĩa như nhau.
    standardize(&mut u, is_test);
    standardize(&mut v, is_test);
    Projected { p: u.into_iter().zip(v).map(|(a, b)| [a, b]).collect(), explained }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::data::{synthetic, Shape};

    #[test]
    fn eigen_reconstructs_matrix() {
        let n = 12;
        let mut rng = Rng::new(3);
        let mut a = vec![0.0; n * n];
        for i in 0..n {
            for j in 0..=i {
                let v = rng.normal();
                a[i * n + j] = v;
                a[j * n + i] = v;
            }
        }
        // A = BᵀB để mọi trị riêng không âm.
        let b = a.clone();
        for i in 0..n {
            for j in 0..n {
                a[i * n + j] = (0..n).map(|k| b[k * n + i] * b[k * n + j]).sum();
            }
        }
        let (l, v) = eigen_symmetric(a.clone(), n);
        assert!(l.windows(2).all(|w| w[0] >= w[1]));
        for i in 0..n {
            for j in 0..n {
                let r: f64 = (0..n).map(|k| l[k] * v[k][i] * v[k][j]).sum();
                assert!((r - a[i * n + j]).abs() < 1e-8);
            }
        }
    }

    #[test]
    fn pca_on_iris_matches_reference() {
        let text = std::fs::read_to_string("../assets/data/iris.csv").unwrap();
        let ds = crate::data::Table::parse(&text).unwrap().dataset(4).unwrap();
        let rows: Vec<usize> = (0..150).collect();
        let r = project(&ds, &rows, &[false; 150], Method::Pca, false, [0, 1]);
        // Giá trị scikit-learn công bố cho bộ Iris.
        assert!((r.explained[0] - 0.9246).abs() < 1e-3, "{:?}", r.explained);
        assert!((r.explained[1] - 0.0530).abs() < 1e-3);
        let var: f64 = r.p.iter().map(|p| p[0] * p[0]).sum::<f64>() / 150.0;
        assert!((var - 1.0).abs() < 1e-9);
    }

    #[test]
    fn split_is_stratified() {
        let y: Vec<u8> = (0..100).map(|i| (i < 20) as u8).collect();
        let t = split(&y, 0.3, 1);
        assert_eq!((0..100).filter(|&i| t[i] && y[i] == 1).count(), 6);
        assert_eq!(t.iter().filter(|v| **v).count(), 30);
        assert_eq!(split(&[0, 1], 0.9, 1), [false, false]);
    }

    #[test]
    fn select_pairs_and_rest() {
        let mut ds = synthetic(Shape::Gaussian, [2, 2], 2, 0.1, 1);
        ds.y = vec![0, 1, 2, 2];
        assert_eq!(select(&ds, None, 2), (vec![0, 1, 2, 3], vec![0, 0, 1, 1]));
        assert_eq!(select(&ds, Some(0), 1), (vec![0, 1], vec![0, 1]));
    }
}
