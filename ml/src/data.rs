//! Dữ liệu gốc: đọc CSV và sinh dữ liệu mô phỏng.

use crate::rng::Rng;
use std::f64::consts::PI;

pub const MAX_ROWS: usize = 2000;
pub const MAX_FEATURES: usize = 200;
pub const MAX_CLASSES: usize = 20;

/// Bảng dữ liệu nhiều chiều, lưu theo hàng.
#[derive(Clone, Debug, PartialEq)]
pub struct Dataset {
    pub features: Vec<String>,
    pub classes: Vec<String>,
    pub x: Vec<f64>,
    pub y: Vec<usize>,
    /// Số dòng bị bỏ vì thiếu giá trị.
    pub dropped: usize,
    /// Số dòng hợp lệ trước khi lấy mẫu bớt (bằng `len()` nếu không phải bớt).
    pub total: usize,
}

impl Dataset {
    pub fn len(&self) -> usize {
        self.y.len()
    }
    pub fn is_empty(&self) -> bool {
        self.y.is_empty()
    }
    pub fn dims(&self) -> usize {
        self.features.len()
    }
    pub fn row(&self, i: usize) -> &[f64] {
        let d = self.dims();
        &self.x[i * d..(i + 1) * d]
    }
    pub fn class_count(&self, c: usize) -> usize {
        self.y.iter().filter(|&&v| v == c).count()
    }
}

fn split_line(line: &str, delim: Option<char>) -> Vec<String> {
    let Some(delim) = delim else {
        return line.split_whitespace().map(str::to_string).collect();
    };
    let mut out = Vec::new();
    let mut cur = String::new();
    let mut quoted = false;
    let mut chars = line.chars().peekable();
    while let Some(c) = chars.next() {
        match c {
            '"' if quoted && chars.peek() == Some(&'"') => {
                cur.push('"');
                chars.next();
            }
            '"' => quoted = !quoted,
            c if c == delim && !quoted => out.push(std::mem::take(&mut cur).trim().to_string()),
            c => cur.push(c),
        }
    }
    out.push(cur.trim().to_string());
    out
}

fn is_missing(s: &str) -> bool {
    matches!(s.to_ascii_lowercase().as_str(), "" | "?" | "na" | "n/a" | "nan" | "null")
}

/// Bảng chữ đã tách cột, dùng để hỏi người dùng cột nhãn trước khi chuyển thành số.
#[derive(Clone, Debug, PartialEq)]
pub struct Table {
    pub header: Vec<String>,
    pub rows: Vec<Vec<String>>,
    decimal_comma: bool,
}

impl Table {
    pub fn parse(text: &str) -> Result<Table, String> {
        let text = text.trim_start_matches('\u{feff}');
        let mut lines = text.lines().filter(|l| !l.trim().is_empty() && !l.starts_with('@'));
        let first = lines.next().ok_or("Tệp không có dữ liệu.")?;
        let delim = [',', ';', '\t']
            .into_iter()
            .map(|c| (first.matches(c).count(), c))
            .max_by_key(|&(n, _)| n)
            .filter(|&(n, _)| n > 0)
            .map(|(_, c)| c);
        // Tệp dùng ";" có thể chứa "," vì "," là dấu thập phân.
        let delim = if first.contains(';') { Some(';') } else { delim };
        let mut rows: Vec<Vec<String>> = vec![split_line(first, delim)];
        rows.extend(lines.map(|l| split_line(l, delim)));
        let width = rows[0].len();
        if width < 2 {
            return Err("Tệp cần ít nhất hai cột: một đặc trưng và một nhãn.".into());
        }
        if let Some(bad) = rows.iter().position(|r| r.len() != width) {
            return Err(format!(
                "Dòng {} có {} cột, trong khi dòng đầu có {} cột.",
                bad + 1,
                rows[bad].len(),
                width
            ));
        }
        let decimal_comma = delim == Some(';');
        let mut table = Table { header: Vec::new(), rows, decimal_comma };
        // Dòng đầu là tiêu đề nếu có ô chữ nằm trên một cột số.
        let has_header = table.rows.len() > 1
            && (0..width).any(|c| {
                let head = &table.rows[0][c];
                !is_missing(head) && table.number(head).is_none() && table.number(&table.rows[1][c]).is_some()
            });
        table.header = if has_header {
            table.rows.remove(0)
        } else {
            (1..=width).map(|i| format!("Cột {i}")).collect()
        };
        Ok(table)
    }

    fn number(&self, s: &str) -> Option<f64> {
        let v = if self.decimal_comma { s.replace(',', ".").parse::<f64>() } else { s.parse::<f64>() };
        v.ok().filter(|v| v.is_finite())
    }

    /// Cột nhãn thường nằm cuối, đôi khi nằm đầu.
    pub fn guess_label(&self) -> usize {
        let last = self.header.len() - 1;
        if self.dataset(last).is_err() && self.dataset(0).is_ok() { 0 } else { last }
    }

    /// Chuyển thành dữ liệu số với cột `label` làm nhãn. Cột chữ khác bị bỏ qua.
    pub fn dataset(&self, label: usize) -> Result<Dataset, String> {
        let width = self.header.len();
        let label = label.min(width - 1);
        let cols: Vec<usize> = (0..width)
            .filter(|&c| c != label)
            .filter(|&c| {
                let mut any = false;
                self.rows.iter().all(|r| {
                    is_missing(&r[c]) || {
                        any = true;
                        self.number(&r[c]).is_some()
                    }
                }) && any
            })
            .collect();
        if cols.is_empty() {
            return Err("Không có cột số nào để làm đặc trưng.".into());
        }
        if cols.len() > MAX_FEATURES {
            return Err(format!("Tệp có {} đặc trưng, tối đa là {MAX_FEATURES}.", cols.len()));
        }
        let complete: Vec<&Vec<String>> = self
            .rows
            .iter()
            .filter(|r| !is_missing(&r[label]) && cols.iter().all(|&c| !is_missing(&r[c])))
            .collect();
        let total = complete.len();
        let kept: Vec<&Vec<String>> = if total > MAX_ROWS {
            (0..MAX_ROWS).map(|i| complete[i * total / MAX_ROWS]).collect()
        } else {
            complete
        };

        let mut classes: Vec<String> = Vec::new();
        for r in &kept {
            if !classes.contains(&r[label]) {
                classes.push(r[label].clone());
                if classes.len() > MAX_CLASSES {
                    return Err(format!(
                        "Cột \"{}\" có hơn {MAX_CLASSES} giá trị khác nhau nên không giống nhãn lớp. Hãy chọn cột khác.",
                        self.header[label]
                    ));
                }
            }
        }
        if classes.len() < 2 {
            return Err(format!("Cột \"{}\" cần ít nhất hai lớp.", self.header[label]));
        }
        if classes.iter().all(|c| self.number(c).is_some()) {
            classes.sort_by(|a, b| self.number(a).partial_cmp(&self.number(b)).unwrap());
        }

        let mut x = Vec::with_capacity(kept.len() * cols.len());
        let mut y = Vec::with_capacity(kept.len());
        for r in &kept {
            x.extend(cols.iter().map(|&c| self.number(&r[c]).unwrap_or(0.0)));
            y.push(classes.iter().position(|c| *c == r[label]).unwrap());
        }
        Ok(Dataset {
            features: cols.iter().map(|&c| self.header[c].clone()).collect(),
            classes,
            x,
            y,
            dropped: self.rows.len() - total,
            total,
        })
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Shape {
    Gaussian,
    Overlap,
    Outliers,
    Uniform,
    Vertical,
    Horizontal,
    Discs,
    Circles,
    Moons,
    Xor,
    Spirals,
}

impl Shape {
    pub const ALL: [Shape; 11] = [
        Shape::Gaussian,
        Shape::Overlap,
        Shape::Outliers,
        Shape::Uniform,
        Shape::Vertical,
        Shape::Horizontal,
        Shape::Discs,
        Shape::Circles,
        Shape::Moons,
        Shape::Xor,
        Shape::Spirals,
    ];

    pub fn name(self) -> &'static str {
        match self {
            Shape::Gaussian => "Hai cụm Gauss",
            Shape::Overlap => "Hai cụm Gauss chồng lấn",
            Shape::Outliers => "Hai cụm Gauss có điểm ngoại lai",
            Shape::Uniform => "Hai ô phân phối đều",
            Shape::Vertical => "Chia theo chiều dọc",
            Shape::Horizontal => "Chia theo chiều ngang",
            Shape::Discs => "Hai đĩa tròn cạnh nhau",
            Shape::Circles => "Hai vòng tròn đồng tâm",
            Shape::Moons => "Hai nửa vầng trăng",
            Shape::Xor => "Bàn cờ XOR",
            Shape::Spirals => "Hai đường xoắn ốc",
        }
    }
}

/// Sinh dữ liệu mô phỏng. `noise` nằm trong [0, 1]; các chiều từ thứ ba trở đi chỉ là nhiễu.
pub fn synthetic(shape: Shape, n: [usize; 2], dims: usize, noise: f64, seed: u64) -> Dataset {
    let dims = dims.max(2);
    let mut rng = Rng::new(seed);
    let mut x = Vec::with_capacity((n[0] + n[1]) * dims);
    let mut y = Vec::with_capacity(n[0] + n[1]);
    let blob = 0.25 + 1.2 * noise;
    let jitter = 0.7 * noise;
    for (c, &count) in n.iter().enumerate() {
        let s = if c == 0 { -1.0 } else { 1.0 };
        for i in 0..count {
            let t = (i as f64 + 0.5) / count as f64;
            let (px, py, spread) = match shape {
                Shape::Gaussian => (2.0 * s, -s, blob),
                Shape::Overlap => (0.9 * s, 0.0, 0.7 + blob),
                Shape::Outliers => {
                    // Khoảng 5% số điểm nằm nhầm sang cụm của lớp kia.
                    let s = if i * 20 < count { -s } else { s };
                    (2.0 * s, -s, blob)
                }
                Shape::Uniform => (rng.range(-2.0, 2.0) + 2.5 * s, rng.range(-2.0, 2.0) - s, jitter),
                Shape::Vertical => (rng.range(0.5, 3.5) * s, rng.range(-3.0, 3.0), jitter),
                Shape::Horizontal => (rng.range(-4.0, 4.0), -rng.range(0.5, 3.0) * s, jitter),
                Shape::Discs => {
                    let (r, a) = (1.8 * rng.uniform().sqrt(), rng.range(0.0, 2.0 * PI));
                    (r * a.cos() + 2.0 * s, r * a.sin(), jitter)
                }
                Shape::Circles => {
                    let (r, a) = (if c == 0 { 3.0 } else { 1.3 }, rng.range(0.0, 2.0 * PI));
                    (r * a.cos(), r * a.sin(), jitter)
                }
                Shape::Moons => {
                    let a = PI * t;
                    if c == 0 {
                        (2.2 * a.cos() - 1.1, 2.2 * a.sin() - 0.6, jitter)
                    } else {
                        (1.1 - 2.2 * a.cos(), 0.6 - 2.2 * a.sin(), jitter)
                    }
                }
                Shape::Xor => {
                    let flip = if i % 2 == 0 { 1.0 } else { -1.0 };
                    (rng.range(0.3, 3.0) * flip, rng.range(0.3, 3.0) * flip * -s, jitter)
                }
                Shape::Spirals => {
                    let (r, a) = (0.3 + 2.9 * t, 3.2 * PI * t + if c == 0 { 0.0 } else { PI });
                    (r * a.cos(), r * a.sin(), 0.5 * jitter)
                }
            };
            x.push(px + spread * rng.normal());
            x.push(py + spread * rng.normal());
            x.extend((2..dims).map(|_| 0.4 * rng.normal()));
            y.push(c);
        }
    }
    let total = y.len();
    Dataset {
        features: (1..=dims).map(|i| format!("x{i}")).collect(),
        classes: vec!["Lớp A".into(), "Lớp B".into()],
        x,
        y,
        dropped: 0,
        total,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn csv_keeps_every_class() {
        let t = Table::parse("5.1,3.5,setosa\n4,3,versicolor\n6,2,virginica\n").unwrap();
        let d = t.dataset(2).unwrap();
        assert_eq!(d.classes, ["setosa", "versicolor", "virginica"]);
        assert_eq!(d.y, [0, 1, 2]);
        assert_eq!(d.row(0), [5.1, 3.5]);
    }

    #[test]
    fn csv_header_quotes_missing_and_text_columns() {
        let t = Table::parse("\u{feff}nhãn,a,ghi chú,b\r\n1,2.5,\"x, y\",3\r\n0,?,z,4\r\n0,1,z,4\r\n").unwrap();
        assert_eq!(t.header[0], "nhãn");
        assert_eq!(Table::parse("k,a,b\nu,1,x\nv,2,x\n").unwrap().guess_label(), 0);
        let d = t.dataset(0).unwrap();
        assert_eq!(d.features, ["a", "b"]);
        assert_eq!(d.classes, ["0", "1"]);
        assert_eq!((d.len(), d.dropped), (2, 1));
    }

    #[test]
    fn csv_decimal_comma_and_whitespace() {
        let d = Table::parse("1,5;2,5;a\n3,5;4,5;b\n").unwrap().dataset(2).unwrap();
        assert_eq!(d.x, [1.5, 2.5, 3.5, 4.5]);
        let d = Table::parse("1 2 a\n3   4 b\n").unwrap().dataset(2).unwrap();
        assert_eq!(d.x, [1.0, 2.0, 3.0, 4.0]);
    }

    #[test]
    fn csv_errors_are_reported() {
        assert!(Table::parse("").is_err());
        assert!(Table::parse("1,2,a\n1,2\n").is_err());
        assert!(Table::parse("1,2,a\n1,3,a\n").unwrap().dataset(2).is_err());
        let many: String = (0..50).map(|i| format!("1,{i}\n")).collect();
        assert!(Table::parse(&many).unwrap().dataset(1).is_err());
    }

    #[test]
    fn bundled_files_match_their_description() {
        for (file, n, d, c) in [
            ("iris", 150, 4, 3),
            ("pima", 768, 8, 2),
            ("sonar", 208, 60, 2),
            ("banknote", 1372, 4, 2),
            ("ionosphere", 351, 34, 2),
            ("ecoli", 336, 7, 8),
        ] {
            let text = std::fs::read_to_string(format!("../assets/data/{file}.csv")).unwrap();
            let t = Table::parse(&text).unwrap();
            let ds = t.dataset(t.header.len() - 1).unwrap();
            assert_eq!((ds.len(), ds.dims(), ds.classes.len()), (n, d, c), "{file}");
        }
    }

    #[test]
    fn synthetic_is_reproducible() {
        for s in Shape::ALL {
            let a = synthetic(s, [30, 40], 5, 0.3, 7);
            assert_eq!(a, synthetic(s, [30, 40], 5, 0.3, 7));
            assert_eq!((a.len(), a.class_count(1), a.x.len()), (70, 40, 350));
        }
    }
}
