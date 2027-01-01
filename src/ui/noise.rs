//! Đối chiếu Robust SVM với SVM thường: cùng C, cùng đi qua gốc tọa độ, chỉ khác là SVM có ρ = 0.

use super::chart::*;
use crate::state::*;
use leptos::prelude::*;
use ml::models::{Classifier, Robust, Spec};
use std::sync::Arc;

const STEPS: usize = 100;

#[derive(Clone, PartialEq)]
pub struct Noise {
    /// Phần tử 0 là SVM, phần tử 1 là Robust SVM.
    w: [[f64; 2]; 2],
    t: f64,
    rho: f64,
    /// Độ chính xác theo t (phần trăm của ρ_crit) khi mỗi điểm lệch theo hướng xấu nhất.
    curve: [Line; 2],
    clean: [f64; 2],
    worst: [f64; 2],
    on_test: bool,
}

pub fn noise(s: State) -> Option<Arc<Noise>> {
    if s.model.get() != ROBUST {
        return None;
    }
    let problem = s.problem.get().ok()?;
    let plane = &problem.plane;
    if !plane.both_classes_in_train() {
        return None;
    }
    let Spec::Robust { c, t, tol, .. } = s.spec_of(ROBUST) else { return None };
    let make = |t| Robust::new(plane.clone(), c, t, tol, None);
    let rho_crit = make(1.0).margin_radius();
    let w = [0.0, t].map(|t| make(t).solve(ROBUST_LIMIT, |_| ()).w);
    let on_test = !plane.test.is_empty();
    let set = if on_test { &plane.test } else { &plane.train };
    // Lệch tối đa ρ làm khoảng cách có dấu tới biên giảm đúng ρ.
    let accuracy = |w: [f64; 2], rho: f64| {
        let norm = w[0].hypot(w[1]);
        let right = |&&i: &&usize| {
            let f = w[0] * plane.p[i][0] + w[1] * plane.p[i][1];
            if plane.y[i] == 1 { f > rho * norm } else { -f >= rho * norm }
        };
        set.iter().filter(right).count() as f64 / set.len() as f64
    };
    Some(Arc::new(Noise {
        curve: w.map(|w| {
            (0..=STEPS).map(|i| [i as f64, accuracy(w, rho_crit * i as f64 / STEPS as f64)]).collect()
        }),
        clean: w.map(|w| accuracy(w, 0.0)),
        worst: w.map(|w| accuracy(w, t * rho_crit)),
        rho: t * rho_crit,
        w,
        t,
        on_test,
    }))
}

impl Noise {
    pub fn chart(&self) -> Chart {
        let [svm, robust] = self.curve.clone();
        Chart {
            title: "Độ chính xác khi nhiễu tăng, hướng xấu nhất".into(),
            x_label: "Mức nhiễu t (%)",
            x: [0.0, 100.0],
            y: [0.0, 1.0],
            unit: Unit::Percent,
            series: vec![Series::line("SVM", "test", svm), Series::line("Robust SVM", "train", robust)],
            marks: vec![100.0 * self.t],
            ..Default::default()
        }
    }
}

/// Bảng đối chiếu Robust SVM với SVM.
#[component]
pub fn NoiseTable(#[prop(into)] noise: Signal<Option<Arc<Noise>>>) -> impl IntoView {
    move || {
        noise.get().map(|d| {
            let row = |name: String, f: &dyn Fn(usize) -> String| {
                view! { <tr><th scope="row">{name}</th><td>{f(0)}</td><td>{f(1)}</td></tr> }
            };
            let norm = |k: usize| d.w[k][0].hypot(d.w[k][1]);
            let set = if d.on_test { "tập kiểm tra" } else { "tập học" };
            view! {
                <div class="duel">
                    <h3>"Đối chiếu với SVM"</h3>
                    <table>
                        <thead>
                            <tr><td></td><th scope="col">"SVM"</th><th scope="col">"Robust SVM"</th></tr>
                        </thead>
                        <tbody>
                            {row("w₁".into(), &|k| vn(d.w[k][0], 4))}
                            {row("w₂".into(), &|k| vn(d.w[k][1], 4))}
                            {row("Bề rộng lề 2/‖w‖".into(), &|k| vn(2.0 / norm(k), 3))}
                            {row("Đúng khi không nhiễu".into(), &|k| percent(Some(d.clean[k])))}
                            {row(format!("Đúng khi nhiễu ρ = {}", vn(d.rho, 3)), &|k| percent(Some(d.worst[k])))}
                        </tbody>
                    </table>
                    <p class="note">
                        {format!(
                            "Cả hai dùng cùng C và đi qua gốc tọa độ; SVM là trường hợp ρ = 0. Độ chính xác tính trên {set}. Dòng có nhiễu giả sử mỗi điểm lệch ρ theo hướng xấu nhất.",
                        )}
                    </p>
                </div>
            }
        })
    }
}
