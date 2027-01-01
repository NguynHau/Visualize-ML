//! Trạng thái giao diện và các phép biến đổi dữ liệu phụ thuộc vào nó.

use crate::catalog::{self, SAMPLES};
use leptos::prelude::*;
use ml::{
    data::{synthetic, Dataset, Shape, Table},
    field::View,
    metrics::Confusion,
    models::{Kernel, Metric, Rounds, Spec},
    project::{project, select, split, Method, Plane},
    Point,
};
use std::sync::Arc;

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Source {
    Sample,
    Synthetic,
    Draw,
    File,
}
pub const SOURCES: [Source; 4] = [Source::Sample, Source::Synthetic, Source::Draw, Source::File];

pub const MODELS: [&str; 9] = [
    "SVM",
    "Robust SVM",
    "Robust SVM + Safe screening",
    "Logistic Regression",
    "Perceptron",
    "K láng giềng (KNN)",
    "Cây quyết định",
    "Naive Bayes",
    "LDA",
];
pub const SVM: usize = 0;
pub const ROBUST: usize = 1;
pub const SCREENED: usize = 2;
pub const LOGISTIC: usize = 3;
pub const PERCEPTRON: usize = 4;
pub const KNN: usize = 5;
pub const TREE: usize = 6;
pub const BAYES: usize = 7;

pub const LAMBDAS: [f64; 10] = [0.0001, 0.001, 0.005, 0.01, 0.05, 0.1, 0.5, 1.0, 5.0, 10.0];
pub const RATES: [f64; 9] = [0.001, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 1.0];
pub const GAMMAS: [f64; 7] = [0.05, 0.1, 0.25, 0.5, 1.0, 2.0, 5.0];
pub const EPOCHS: [usize; 8] = [50, 100, 200, 500, 1000, 2000, 3000, 5000];
pub const PENALTIES: [f64; 9] = [0.01, 0.02, 0.05, 0.1, 0.2, 0.5, 1.0, 2.0, 5.0];
pub const FIRST_TOLS: [f64; 3] = [0.1, 0.01, 0.001];
pub const LAST_TOLS: [f64; 3] = [1e-3, 1e-4, 1e-6];
/// Nghiệm lệch nghiệm đúng không quá √(2·tol), nên 1e-8 cho sai số dưới 1,5e-4.
pub const GAP_TOLS: [f64; 3] = [1e-6, 1e-7, 1e-8];
/// Robust SVM chạy tới khi đạt khoảng cách đối ngẫu; đây chỉ là chốt chặn.
pub const ROBUST_LIMIT: usize = 20_000;
pub const SMOOTHINGS: [f64; 6] = [1e-9, 1e-6, 1e-4, 1e-2, 0.1, 1.0];
pub const MIN_SPLITS: [usize; 5] = [2, 5, 10, 20, 50];
/// Số epoch mỗi giây; `None` là nhanh hết mức máy cho phép.
pub const SPEEDS: [Option<f64>; 4] = [Some(10.0), Some(60.0), Some(300.0), None];

/// Vùng vẽ khi tự chấm điểm.
pub const DRAW_VIEW: View = View { x0: -5.0, x1: 5.0, y0: -3.5, y1: 3.5 };

/// Bài toán nhị phân đã sẵn sàng để học.
#[derive(Clone, Debug)]
pub struct Problem {
    pub plane: Arc<Plane>,
    pub explained: Vec<f64>,
    pub bounds: View,
    pub names: [String; 2],
    pub axes: [String; 2],
}

#[derive(Clone, Debug, Default, PartialEq)]
pub struct Stats {
    pub confusion: Confusion,
    pub auc: Option<f64>,
    pub loss: f64,
}

pub type Line = Vec<[f64; 2]>;

/// Kết quả của mô hình tại thời điểm hiện tại; phần tử 0 là tập học, 1 là tập kiểm tra.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Snapshot {
    pub ready: bool,
    pub iterative: bool,
    pub finished: bool,
    pub converged: bool,
    pub epoch: usize,
    pub loss_name: &'static str,
    pub stats: [Stats; 2],
    pub summary: Vec<(&'static str, String)>,
    /// Giá trị hàm mục tiêu gốc và đối ngẫu theo epoch.
    pub objective: [Line; 2],
    pub loss: [Line; 2],
    pub accuracy: [Line; 2],
    pub roc: [Line; 2],
    pub curve: [Line; 2],
    /// Phân bố điểm số của hai lớp: [giữa khoảng, tỉ lệ].
    pub spread: [Line; 2],
    /// Mô hình có hai lề f(x) = ±1.
    pub margins: bool,
    /// Bán kính vùng nhiễu ρ = t·ρ_crit của Robust SVM, các mô hình khác là 0.
    pub rho: f64,
}

#[derive(Clone, Debug, PartialEq)]
pub struct Answer {
    pub at: Point,
    pub class: usize,
    pub score: f64,
    /// Xác suất thuộc lớp B, nếu mô hình có cho xác suất.
    pub prob: Option<f64>,
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Brush {
    A,
    B,
    Erase,
    Ask,
}
pub const BRUSHES: [Brush; 4] = [Brush::A, Brush::B, Brush::Erase, Brush::Ask];

#[derive(Clone, Copy)]
pub struct State {
    pub source: RwSignal<Source>,
    pub sample: RwSignal<usize>,
    pub shape: RwSignal<usize>,
    pub count: [RwSignal<usize>; 2],
    pub dims: RwSignal<usize>,
    pub noise: RwSignal<usize>,
    pub seed: RwSignal<u64>,
    pub drawn: RwSignal<Vec<(Point, u8)>>,
    pub brush: RwSignal<Brush>,
    pub file_name: RwSignal<String>,
    pub file: RwSignal<Option<Arc<Result<Table, String>>>>,
    pub label: RwSignal<usize>,

    pub class_a: RwSignal<Option<usize>>,
    pub class_b: RwSignal<usize>,
    pub test_pct: RwSignal<usize>,
    pub split_seed: RwSignal<u64>,
    pub pca: RwSignal<bool>,
    pub scale: RwSignal<bool>,
    pub axes: [RwSignal<usize>; 2],

    pub model: RwSignal<usize>,
    pub kernel: RwSignal<usize>,
    pub gamma: RwSignal<usize>,
    pub degree: RwSignal<usize>,
    pub lambda: RwSignal<usize>,
    pub rate: RwSignal<usize>,
    pub epochs: RwSignal<usize>,
    pub penalty: RwSignal<usize>,
    /// ρ tính theo phần trăm của ρ_crit.
    pub radius: RwSignal<usize>,
    pub rounds: RwSignal<usize>,
    pub first_tol: RwSignal<usize>,
    pub last_tol: RwSignal<usize>,
    pub gap_tol: RwSignal<usize>,
    pub k: RwSignal<usize>,
    pub metric: RwSignal<usize>,
    pub depth: RwSignal<usize>,
    pub min_split: RwSignal<usize>,
    pub smoothing: RwSignal<usize>,
    pub shrinkage: RwSignal<usize>,
    /// Độ mạnh của nhiễu cộng vào tập kiểm tra, phần trăm độ lệch chuẩn của dữ liệu.
    pub test_noise: RwSignal<usize>,

    pub playing: RwSignal<bool>,
    pub speed: RwSignal<usize>,
    pub snapshot: RwSignal<Snapshot>,
    pub answer: RwSignal<Option<Answer>>,
    pub theme: RwSignal<usize>,
    pub dark: RwSignal<bool>,

    pub dataset: Memo<Result<Arc<Dataset>, String>>,
    pub problem: Memo<Result<Arc<Problem>, String>>,
}

impl PartialEq for Problem {
    fn eq(&self, other: &Self) -> bool {
        // So sánh theo địa chỉ: mỗi lần tính lại là một bài toán mới.
        Arc::ptr_eq(&self.plane, &other.plane)
    }
}

impl State {
    pub fn new() -> Self {
        catalog::init();
        let source = RwSignal::new(Source::Sample);
        let sample = RwSignal::new(0);
        let shape = RwSignal::new(8);
        let count = [RwSignal::new(100), RwSignal::new(100)];
        let dims = RwSignal::new(2);
        let noise = RwSignal::new(25);
        let seed = RwSignal::new(1);
        let drawn = RwSignal::new(Vec::<(Point, u8)>::new());
        let file = RwSignal::new(None::<Arc<Result<Table, String>>>);
        let label = RwSignal::new(0);
        let class_a = RwSignal::new(None);
        let class_b = RwSignal::new(SAMPLES[0].target());
        let test_pct = RwSignal::new(30);
        let split_seed = RwSignal::new(1);
        let pca = RwSignal::new(true);
        let scale = RwSignal::new(true);
        let axes = [RwSignal::new(0), RwSignal::new(1)];

        let dataset = Memo::new(move |_| -> Result<Arc<Dataset>, String> {
            match source.get() {
                Source::Sample => SAMPLES[sample.get()].get().ok_or("Chưa tải xong dữ liệu.".into()),
                Source::Synthetic => Ok(Arc::new(synthetic(
                    Shape::ALL[shape.get()],
                    [count[0].get(), count[1].get()],
                    dims.get(),
                    noise.get() as f64 / 100.0,
                    seed.get(),
                ))),
                Source::Draw => {
                    let pts = drawn.get();
                    Ok(Arc::new(Dataset {
                        features: vec!["x1".into(), "x2".into()],
                        classes: vec!["Lớp A".into(), "Lớp B".into()],
                        x: pts.iter().flat_map(|p| p.0).collect(),
                        y: pts.iter().map(|p| p.1 as usize).collect(),
                        dropped: 0,
                        total: pts.len(),
                    }))
                }
                Source::File => match file.get().as_deref() {
                    None => Err("Chọn một tệp CSV để bắt đầu.".into()),
                    Some(Err(e)) => Err(e.clone()),
                    Some(Ok(table)) => table.dataset(label.get()).map(Arc::new),
                },
            }
        });

        let problem = Memo::new(move |_| -> Result<Arc<Problem>, String> {
            let ds = dataset.get()?;
            let b = class_b.get().min(ds.classes.len() - 1);
            let a = class_a.get().filter(|&a| a != b && a < ds.classes.len());
            let (rows, y) = select(&ds, a, b);
            let draw = source.get() == Source::Draw;
            let fraction = if draw { 0.0 } else { test_pct.get() as f64 / 100.0 };
            let is_test = split(&y, fraction, split_seed.get());
            let flat = draw || (source.get() == Source::Synthetic && ds.dims() == 2);
            let method = if flat {
                Method::Identity
            } else if pca.get() {
                Method::Pca
            } else {
                Method::Features
            };
            let ax = [axes[0].get(), axes[1].get()].map(|v| v.min(ds.dims() - 1));
            let out = project(&ds, &rows, &is_test, method, scale.get(), ax);
            let axis = |k: usize| match method {
                Method::Identity => ds.features[k].clone(),
                Method::Pca => format!(
                    "PC{} ({}% phương sai)",
                    ax[k] + 1,
                    vn(100.0 * out.explained.get(ax[k]).copied().unwrap_or(0.0), 1)
                ),
                Method::Features => format!("{} (chuẩn hóa)", ds.features[ax[k]]),
            };
            let other = match a {
                Some(a) => ds.classes[a].clone(),
                None if ds.classes.len() == 2 => ds.classes[1 - b].clone(),
                None => "Các lớp còn lại".into(),
            };
            Ok(Arc::new(Problem {
                bounds: if draw { DRAW_VIEW } else { bounds(&out.p) },
                names: [other, ds.classes[b].clone()],
                axes: [axis(0), axis(1)],
                plane: Arc::new(Plane::new(out.p, y, &is_test)),
                explained: out.explained,
            }))
        });

        State {
            source,
            sample,
            shape,
            count,
            dims,
            noise,
            seed,
            drawn,
            brush: RwSignal::new(Brush::A),
            file_name: RwSignal::new(String::new()),
            file,
            label,
            class_a,
            class_b,
            test_pct,
            split_seed,
            pca,
            scale,
            axes,
            model: RwSignal::new(0),
            kernel: RwSignal::new(1),
            gamma: RwSignal::new(3),
            degree: RwSignal::new(2),
            lambda: RwSignal::new(3),
            rate: RwSignal::new(5),
            epochs: RwSignal::new(3),
            penalty: RwSignal::new(2),
            radius: RwSignal::new(10),
            rounds: RwSignal::new(6),
            first_tol: RwSignal::new(1),
            last_tol: RwSignal::new(2),
            gap_tol: RwSignal::new(2),
            k: RwSignal::new(5),
            metric: RwSignal::new(0),
            depth: RwSignal::new(5),
            min_split: RwSignal::new(0),
            smoothing: RwSignal::new(0),
            shrinkage: RwSignal::new(0),
            test_noise: RwSignal::new(50),
            playing: RwSignal::new(true),
            speed: RwSignal::new(1),
            snapshot: RwSignal::new(Snapshot::default()),
            answer: RwSignal::new(None),
            theme: RwSignal::new(0),
            dark: RwSignal::new(false),
            dataset,
            problem,
        }
    }

    /// Đưa lựa chọn lớp và trục về mặc định khi chuyển sang dữ liệu khác.
    pub fn reset_selection(&self) {
        let source = self.source.get_untracked();
        self.class_a.set(None);
        self.axes[0].set(0);
        self.axes[1].set(1);
        self.scale.set(source != Source::Synthetic);
        self.class_b.set(match source {
            Source::Sample => SAMPLES[self.sample.get_untracked()].target(),
            // Lớp cuối; `problem` tự giới hạn theo số lớp thật.
            Source::File => usize::MAX,
            _ => 1,
        });
    }

    pub fn class_b_index(&self) -> usize {
        let n = self.dataset.with(|d| d.as_ref().map_or(1, |d| d.classes.len()));
        self.class_b.get().min(n - 1)
    }

    /// Dữ liệu đang có nhiều hơn hai chiều nên cần chọn cách đưa về mặt phẳng.
    pub fn needs_projection(&self) -> bool {
        match self.source.get() {
            Source::Draw => false,
            Source::Synthetic => self.dims.get() > 2,
            _ => true,
        }
    }

    pub fn spec_of(&self, model: usize) -> Spec {
        let (lambda, lr) = (LAMBDAS[self.lambda.get()], RATES[self.rate.get()]);
        match model {
            SVM => Spec::Svm {
                kernel: match self.kernel.get() {
                    0 => Kernel::Linear,
                    1 => Kernel::Rbf { gamma: GAMMAS[self.gamma.get()] },
                    2 => Kernel::Poly { degree: self.degree.get() as u32 },
                    _ => Kernel::Sigmoid,
                },
                lambda,
                lr,
            },
            ROBUST | SCREENED => Spec::Robust {
                c: PENALTIES[self.penalty.get()],
                t: self.radius.get() as f64 / 100.0,
                tol: GAP_TOLS[self.gap_tol.get()],
                rounds: (model == SCREENED).then(|| Rounds {
                    max: self.rounds.get(),
                    first_tol: FIRST_TOLS[self.first_tol.get()],
                    last_tol: LAST_TOLS[self.last_tol.get()],
                }),
            },
            LOGISTIC => Spec::Logistic { lambda, lr },
            PERCEPTRON => Spec::Perceptron { lr, seed: 1 },
            KNN => Spec::Knn {
                k: self.k.get(),
                metric: if self.metric.get() == 0 { Metric::Euclidean } else { Metric::Manhattan },
            },
            TREE => Spec::Tree { depth: self.depth.get(), min_split: MIN_SPLITS[self.min_split.get()] },
            BAYES => Spec::Bayes { smoothing: SMOOTHINGS[self.smoothing.get()] },
            _ => Spec::Lda { shrinkage: self.shrinkage.get() as f64 / 100.0 },
        }
    }

    /// Số epoch tối đa của một mô hình.
    pub fn limit_of(&self, model: usize) -> usize {
        if model == ROBUST || model == SCREENED { ROBUST_LIMIT } else { EPOCHS[self.epochs.get()] }
    }

    pub fn ask_mode(&self) -> bool {
        self.source.get_untracked() != Source::Draw || self.brush.get_untracked() == Brush::Ask
    }
}

/// Khung bao mọi điểm, chừa lề 8%.
fn bounds(p: &[Point]) -> View {
    let range = |k: usize| {
        let (lo, hi) = p.iter().fold((f64::MAX, f64::MIN), |(a, b), q| (a.min(q[k]), b.max(q[k])));
        if p.is_empty() {
            return (-1.0, 1.0);
        }
        let pad = (0.08 * (hi - lo)).max(0.25);
        (lo - pad, hi + pad)
    };
    let ((x0, x1), (y0, y1)) = (range(0), range(1));
    View { x0, x1, y0, y1 }
}

/// Số thập phân viết theo kiểu Việt Nam.
pub fn vn(v: f64, digits: usize) -> String {
    let s = format!("{v:.digits$}").replace('.', ",");
    // Không hiện "-0,00".
    if s.starts_with('-') && !s.bytes().any(|c| (b'1'..=b'9').contains(&c)) { s[1..].into() } else { s }
}

pub fn percent(v: Option<f64>) -> String {
    v.filter(|v| v.is_finite()).map_or("–".into(), |v| format!("{}%", vn(100.0 * v, 1)))
}
