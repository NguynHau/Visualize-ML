//! Đối chiếu Robust SVM với SVM: cùng C, cùng đi qua gốc tọa độ, chỉ khác là SVM có ρ = 0.
//! Mức nhiễu t chỉ là tham số của Robust SVM nên mọi số liệu của SVM đứng yên khi đổi t.

use super::chart::*;
use crate::state::*;
use leptos::prelude::*;
use ml::{
    metrics::{roc, Confusion},
    models::Robust,
    project::Plane,
};
use std::sync::Arc;

/// Chỉ số của một nghiệm trên tập kiểm tra, hoặc trên tập học nếu không chia tập kiểm tra.
#[derive(Clone, Copy, PartialEq)]
pub struct Score {
    pub accuracy: Option<f64>,
    pub f1: Option<f64>,
    pub auc: Option<f64>,
}

impl Score {
    pub fn new(w: [f64; 2], plane: &Plane) -> Self {
        let scores: Vec<f64> = plane.p.iter().map(|p| w[0] * p[0] + w[1] * p[1]).collect();
        let set = if plane.test.is_empty() { &plane.train } else { &plane.test };
        let c = Confusion::new(&scores, &plane.y, set);
        Score { accuracy: c.accuracy(), f1: c.f1(), auc: roc(&scores, &plane.y, set).map(|r| r.1) }
    }
}

pub fn measured_on(plane: &Plane) -> &'static str {
    if plane.test.is_empty() { "tập học" } else { "tập kiểm tra" }
}

/// Kết quả với mọi mức t, tính một lần cho mỗi bài toán, C và ngưỡng dừng.
#[derive(Clone, PartialEq)]
pub struct Noise {
    /// Nghiệm và chỉ số tại t = 0, 5, …, 90%. Phần tử đầu chính là SVM.
    steps: Vec<([f64; 2], Score)>,
    set: &'static str,
}

const STEP: usize = 5;
const TOP: usize = 90;

pub fn noise(s: State) -> Option<Arc<Noise>> {
    if s.model.get() != ROBUST {
        return None;
    }
    let problem = s.problem.get().ok()?;
    let plane = &problem.plane;
    if !plane.both_classes_in_train() {
        return None;
    }
    // Không đọc t ở đây: kéo thanh trượt t thì không phải giải lại.
    let (c, tol) = (PENALTIES[s.penalty.get()], GAP_TOLS[s.gap_tol.get()]);
    let steps = (0..=TOP / STEP)
        .map(|i| {
            let t = (i * STEP) as f64 / 100.0;
            let w = Robust::new(plane.clone(), c, t, tol, None).solve(ROBUST_LIMIT, |_| ()).w;
            (w, Score::new(w, plane))
        })
        .collect();
    Some(Arc::new(Noise { steps, set: measured_on(plane) }))
}

impl Noise {
    /// Một chỉ số theo t. Đường SVM nằm ngang vì SVM không có t.
    pub fn chart(&self, name: &str, unit: Unit, t: usize, get: fn(&Score) -> Option<f64>) -> Chart {
        let line = |fixed: bool| -> Line {
            let at = |i: usize| get(&self.steps[if fixed { 0 } else { i }].1).unwrap_or(f64::NAN);
            (0..self.steps.len()).map(|i| [(i * STEP) as f64, at(i)]).collect()
        };
        let lines = [line(true), line(false)];
        let y = close_range(&lines);
        let [svm, robust] = lines;
        Chart {
            title: format!("{name} theo mức nhiễu t"),
            x_label: "t (%)",
            x: [0.0, TOP as f64],
            y,
            unit,
            series: vec![Series::line("SVM", "test", svm), Series::line("Robust SVM", "train", robust)],
            marks: vec![t as f64],
            ..Default::default()
        }
    }
}

pub fn row<const N: usize>(name: &'static str, cells: [String; N]) -> impl IntoView {
    view! { <tr><th scope="row">{name}</th>{cells.map(|c| view! { <td>{c}</td> }).collect_view()}</tr> }
}

pub fn decimal(v: Option<f64>) -> String {
    v.map_or("–".into(), |v| vn(v, 3))
}

/// Bảng đối chiếu Robust SVM với SVM.
#[component]
pub fn NoiseTable(s: State, #[prop(into)] noise: Signal<Option<Arc<Noise>>>) -> impl IntoView {
    move || {
        noise.get().map(|d| {
            let pair = [d.steps[0], d.steps[(s.radius.get() / STEP).min(d.steps.len() - 1)]];
            view! {
                <div class="duel">
                    <h3>"Đối chiếu với SVM"</h3>
                    <table>
                        <thead>
                            <tr><td></td><th scope="col">"SVM"</th><th scope="col">"Robust SVM"</th></tr>
                        </thead>
                        <tbody>
                            {row("Accuracy", pair.map(|p| percent(p.1.accuracy)))}
                            {row("F1", pair.map(|p| percent(p.1.f1)))}
                            {row("AUC", pair.map(|p| decimal(p.1.auc)))}
                            {row("w₁", pair.map(|p| vn(p.0[0], 4)))}
                            {row("w₂", pair.map(|p| vn(p.0[1], 4)))}
                            {row("Bề rộng lề 2/‖w‖", pair.map(|p| vn(2.0 / p.0[0].hypot(p.0[1]), 3)))}
                        </tbody>
                    </table>
                    <p class="note">
                        {format!("Cả hai dùng cùng C và đi qua gốc tọa độ. Mức nhiễu t chỉ tác động tới Robust SVM; SVM không có t nên không đổi. Chỉ số tính trên {}.", d.set)}
                    </p>
                </div>
            }
        })
    }
}
