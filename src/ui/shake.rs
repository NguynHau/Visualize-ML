//! Bảng và biểu đồ của phép thử nhiễu ngẫu nhiên trên tập kiểm tra.
//! Độ mạnh của nhiễu ở đây tách hẳn khỏi mức nhiễu t mà Robust SVM giả định lúc học.

use super::{chart::*, noise::measured_on, widgets::Slider};
use crate::state::*;
use gloo_timers::future::TimeoutFuture;
use leptos::prelude::*;
use ml::{
    models::{Robust, Spec},
    stress::{draws, spread, stress, Stat, Stress},
};

const STEP: usize = 10;
const TOP: usize = 150;

#[derive(Clone, PartialEq)]
struct Shake {
    names: Vec<&'static str>,
    /// Kết quả ở từng mức 0, 10, …, 150%.
    levels: Vec<Stress>,
    unit: f64,
    draws: usize,
    set: &'static str,
}

fn shake(s: State) -> RwSignal<Option<Shake>> {
    let result = RwSignal::new(None);
    let run = StoredValue::new(0u32);
    Effect::new(move |_| {
        let model = s.model.get();
        let (spec, problem) = (s.spec_of(model), s.problem.get());
        let id = run.get_value() + 1;
        run.set_value(id);
        let (Spec::Robust { c, t, tol, rounds }, Ok(problem)) = (spec, problem) else { return result.set(None) };
        if !problem.plane.both_classes_in_train() {
            return result.set(None);
        }
        // Mã lượt chạy đổi khi có tham số mới, hoặc mất khi bảng bị gỡ.
        let alive = move || run.try_get_value() == Some(id);
        leptos::task::spawn_local(async move {
            TimeoutFuture::new(200).await;
            if !alive() {
                return;
            }
            let plane = &problem.plane;
            let solve = |t, rounds| Robust::new(plane.clone(), c, t, tol, rounds).solve(ROBUST_LIMIT, |_| ()).w;
            let mut names = vec!["SVM", "Robust SVM"];
            let mut weights = vec![solve(0.0, None), solve(t, None)];
            if rounds.is_some() {
                names.push("+ Safe screening");
                weights.push(solve(t, rounds));
            }
            let (unit, draws) = (spread(plane), draws(plane));
            let mut levels = Vec::new();
            for i in 0..=TOP / STEP {
                TimeoutFuture::new(0).await;
                if !alive() {
                    return;
                }
                levels.push(stress(&weights, plane, unit * (i * STEP) as f64 / 100.0, draws, 1));
            }
            result.set(Some(Shake { names, levels, unit, draws, set: measured_on(plane) }));
        });
    });
    result
}

const METRICS: [&str; 3] = ["Accuracy", "F1", "AUC"];

/// Trung bình ± độ lệch chuẩn; AUC viết dạng số thập phân, còn lại theo phần trăm.
fn text(k: usize, v: Stat) -> String {
    match k {
        _ if !v.mean.is_finite() => "–".into(),
        2 => format!("{} ± {}", vn(v.mean, 3), vn(v.sd, 3)),
        _ => format!("{} ± {}%", vn(100.0 * v.mean, 1), vn(100.0 * v.sd, 1)),
    }
}

fn base(level: usize) -> Chart {
    Chart { x_label: "Nhiễu khi thử (%)", x: [0.0, TOP as f64], marks: vec![level as f64], ..Default::default() }
}

fn line(d: &Shake, get: impl Fn(&Stress) -> f64) -> Line {
    d.levels.iter().enumerate().map(|(i, l)| [(i * STEP) as f64, get(l)]).collect()
}

fn metric_chart(d: &Shake, k: usize, level: usize) -> Chart {
    let last = d.names.len() - 1;
    let lines = [line(d, |l| l.models[0][k].mean), line(d, |l| l.models[last][k].mean)];
    let y = close_range(&lines);
    let [svm, robust] = lines;
    // Robust SVM và bản có sàng lọc cùng nghiệm nên chỉ vẽ mô hình đang chọn.
    let name = if last == 2 { "Robust SVM + Safe screening" } else { "Robust SVM" };
    Chart {
        title: format!("{} trung bình khi có nhiễu", METRICS[k]),
        y,
        unit: if k == 2 { Unit::Plain } else { Unit::Percent },
        series: vec![Series::line("SVM", "test", svm), Series::line(name, "train", robust)],
        ..base(level)
    }
}

fn diff_chart(d: &Shake, level: usize) -> Chart {
    let lines = [0, 1, 2].map(|k| line(d, |l| 100.0 * l.diff[k].mean));
    let top = lines.iter().flatten().map(|p| p[1].abs()).filter(|v| v.is_finite()).fold(0.5, f64::max);
    let step = crate::plot::nice_step(top / 2.0);
    let top = (top / step).ceil() * step;
    let [a, f, u] = lines;
    Chart {
        title: "Robust SVM trừ SVM (điểm %)".into(),
        y: [-top, top],
        series: vec![
            Series::line("Accuracy", "train", a), Series::line("F1", "test", f), Series::line("AUC", "set-s", u),
        ],
        level: Some(0.0),
        ..base(level)
    }
}

/// Chênh lệch trung bình so với sai số chuẩn của nó, để không kết luận từ dao động của lượt thử.
fn verdict(d: &Shake, at: &Stress) -> String {
    let v = at.diff[0];
    let error = v.sd / (d.draws as f64).sqrt();
    let points = vn(100.0 * v.mean.abs(), 2);
    if v.mean.abs() < 5e-5 || v.mean.abs() <= 2.0 * error {
        "Ở mức nhiễu này chưa thấy khác biệt rõ về Accuracy giữa Robust SVM và SVM.".into()
    } else if v.mean > 0.0 {
        format!("Ở mức nhiễu này Robust SVM có Accuracy cao hơn SVM trung bình {points} điểm %.")
    } else {
        format!("Ở mức nhiễu này Robust SVM có Accuracy thấp hơn SVM trung bình {points} điểm %.")
    }
}

#[component]
pub fn ShakeTest(s: State) -> impl IntoView {
    let result = shake(s);
    let level = s.test_noise;
    let shown = Memo::new(move |_| result.with(Option::is_some));
    let charts = move || {
        (0..4)
            .map(|k| {
                let chart = Memo::new(move |_| {
                    result.with(|d| match d {
                        Some(d) if k < 3 => metric_chart(d, k, level.get()),
                        Some(d) => diff_chart(d, level.get()),
                        None => Chart::default(),
                    })
                });
                view! { <LineChart chart /> }
            })
            .collect_view()
    };
    let table = move || {
        result.with(|d| {
            d.as_ref().map(|d| {
                let at = &d.levels[(level.get() / STEP).min(d.levels.len() - 1)];
                view! {
                    <table>
                        <thead>
                            <tr><td></td>{d.names.iter().map(|n| view! { <th scope="col">{*n}</th> }).collect_view()}</tr>
                        </thead>
                        <tbody>
                            {(0..3).map(|k| view! {
                                <tr>
                                    <th scope="row">{METRICS[k]}</th>
                                    {at.models.iter().map(|m| view! { <td>{text(k, m[k])}</td> }).collect_view()}
                                </tr>
                            }).collect_view()}
                        </tbody>
                    </table>
                    <p class="note">
                        {if level.get() == 0 {
                            format!("Chưa có nhiễu nên đây là kết quả gốc trên {}.", d.set)
                        } else {
                            format!(
                                "{} Trung bình ± độ lệch chuẩn qua {} lượt thử trên {}; mọi mô hình nhận cùng một bộ nhiễu.",
                                verdict(d, at), d.draws, d.set,
                            )
                        }}
                    </p>
                }
            })
        })
    };
    move || {
        shown.get().then(|| view! {
            <section class="shake">
                <div class="duel">
                    <h3>"Thử với nhiễu ngẫu nhiên"</h3>
                    <Slider
                        label="Độ mạnh của nhiễu khi thử"
                        hint="Cộng nhiễu Gauss vào các điểm đem thử, tính theo % độ lệch chuẩn của dữ liệu. Mô hình không học lại và không liên quan tới t."
                        value=level on_change=move |v| level.set(v) max=Signal::stored(TOP) step=STEP
                        show=move |v: usize| {
                            let unit = result.with(|d| d.as_ref().map_or(0.0, |d| d.unit));
                            format!("{v}% (σ = {})", vn(unit * v as f64 / 100.0, 3))
                        }
                    />
                    {table}
                </div>
                <div class="charts">{charts()}</div>
            </section>
        })
    }
}
