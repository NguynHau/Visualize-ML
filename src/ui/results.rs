//! Kết quả: chỉ số, ma trận nhầm lẫn, biểu đồ và bảng so sánh.

use super::{chart::*, duel::*, noise::*, shake::ShakeTest, sweep::*, widgets::*};
use crate::{engine, state::*};
use gloo_timers::future::TimeoutFuture;
use leptos::prelude::*;
use ml::models::build;
use std::sync::Arc;

fn st() -> State {
    expect_context()
}

#[component]
pub fn Results() -> impl IntoView {
    let s = st();
    let set = RwSignal::new(1usize);
    let has_test = Memo::new(move |_| s.problem.with(|p| p.as_ref().is_ok_and(|p| !p.plane.test.is_empty())));
    let set_index = Memo::new(move |_| if has_test.get() { set.get() } else { 0 });
    let stats = Memo::new(move |_| {
        s.snapshot.with(|n| n.ready.then(|| n.stats[set_index.get()].clone()))
    });
    let names = Memo::new(move |_| s.problem.with(|p| p.as_ref().map_or(Default::default(), |p| p.names.clone())));
    let metric = move |f: fn(&ml::metrics::Confusion) -> Option<f64>| {
        move || percent(stats.with(|v| v.as_ref().and_then(|v| f(&v.confusion))))
    };
    let cell = move |f: fn(&ml::metrics::Confusion) -> usize, good: bool| {
        let share = move || {
            stats.with(|v| {
                v.as_ref().map_or(0.0, |v| f(&v.confusion) as f64 / v.confusion.total().max(1) as f64)
            })
        };
        view! {
            <td class=if good { "good" } else { "bad" } style:--v=move || format!("{:.3}", share())>
                {move || stats.with(|v| v.as_ref().map_or("–".into(), |v| f(&v.confusion).to_string()))}
            </td>
        }
    };
    view! {
        <section class="card">
            <h2>"Kết quả"</h2>
            <Segmented
                label="Tập đánh giá"
                options=Signal::derive(move || {
                    if has_test.get() { vec!["Tập học".into(), "Tập kiểm tra".into()] } else { vec!["Tập học".into()] }
                })
                value=set_index
                on_change=move |i| set.set(i)
            />
            <div class="hero">
                <strong>{metric(|c| c.accuracy())}</strong>
                <span>"Độ chính xác"</span>
            </div>
            <dl class="metrics">
                <div title="Trong các điểm đoán là lớp B, bao nhiêu điểm đúng">
                    <dt>"Precision"</dt><dd>{metric(|c| c.precision())}</dd>
                </div>
                <div title="Trong các điểm thật sự thuộc lớp B, mô hình tìm được bao nhiêu">
                    <dt>"Recall"</dt><dd>{metric(|c| c.recall())}</dd>
                </div>
                <div title="Trung bình điều hòa của Precision và Recall">
                    <dt>"F1"</dt><dd>{metric(|c| c.f1())}</dd>
                </div>
                <div title="Diện tích dưới đường ROC: 1 là hoàn hảo, 0,5 là đoán bừa">
                    <dt>"AUC"</dt>
                    <dd>{move || stats.with(|v| v.as_ref().and_then(|v| v.auc).map_or("–".into(), |a| vn(a, 3)))}</dd>
                </div>
                <div>
                    <dt>{move || s.snapshot.with(|n| if n.ready { n.loss_name } else { "Mất mát" })}</dt>
                    <dd>{move || stats.with(|v| v.as_ref().map_or("–".into(), |v| vn(v.loss, 3)))}</dd>
                </div>
            </dl>
        </section>
        <section class="card">
            <h2>"Ma trận nhầm lẫn"</h2>
            <table class="confusion">
                <thead>
                    <tr><td></td><th scope="col">"Đoán A"</th><th scope="col">"Đoán B"</th></tr>
                </thead>
                <tbody>
                    <tr>
                        <th scope="row"><i class="dot a"></i>{move || names.with(|n| n[0].clone())}</th>
                        {cell(|c| c.tn, true)} {cell(|c| c.fp, false)}
                    </tr>
                    <tr>
                        <th scope="row"><i class="dot b"></i>{move || names.with(|n| n[1].clone())}</th>
                        {cell(|c| c.fn_, false)} {cell(|c| c.tp, true)}
                    </tr>
                </tbody>
            </table>
        </section>
        <section class="card">
            <h2>"Điểm truy vấn"</h2>
            {move || match s.answer.get() {
                None => view! {
                    <p class="note">"Bấm lên biểu đồ để hỏi mô hình đoán gì tại một vị trí."</p>
                }.into_any(),
                Some(a) => view! {
                    <p class="answer">
                        <i class=if a.class == 1 { "dot b" } else { "dot a" }></i>
                        {names.with(|n| n[a.class].clone())}
                    </p>
                    <dl class="metrics">
                        <div><dt>"Vị trí"</dt><dd>{format!("({}; {})", vn(a.at[0], 2), vn(a.at[1], 2))}</dd></div>
                        {match a.prob {
                            Some(p) => view! { <div><dt>"Tỉ lệ lớp B"</dt><dd>{percent(Some(p))}</dd></div> }.into_any(),
                            None => view! { <div><dt>"Điểm số f(x)"</dt><dd>{vn(a.score, 3)}</dd></div> }.into_any(),
                        }}
                    </dl>
                }.into_any(),
            }}
        </section>
        <section class="card" hidden=move || s.snapshot.with(|n| n.summary.is_empty())>
            <h2>"Tham số đã học"</h2>
            <dl class="metrics">
                {move || {
                    s.snapshot.with(|n| {
                        n.summary
                            .iter()
                            .map(|(k, v)| view! { <div><dt>{*k}</dt><dd>{v.replace('.', ",")}</dd></div> })
                            .collect_view()
                    })
                }}
            </dl>
        </section>
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum View {
    Convergence,
    Screening,
    AccuracyByNoise,
    F1ByNoise,
    AucByNoise,
    TimeByPenalty,
    RateByPenalty,
    VisitsByPenalty,
    Objective,
    Loss,
    Accuracy,
    Curve,
    Spread,
    Roc,
}

/// Các biểu đồ của mô hình đang chọn, hoặc bảng so sánh chín mô hình.
#[component]
pub fn Analysis() -> impl IntoView {
    let s = st();
    let tab = RwSignal::new(0usize);
    view! {
        <section class="card analysis">
            <Segmented label="Phân tích" options=Signal::stored(["Biểu đồ", "So sánh mô hình"].map(String::from).to_vec())
                value=tab on_change=move |i: usize| tab.set(i) />
            <Swap key=tab render=move |v| {
                if v == 1 { view! { <Compare /> }.into_any() } else { view! { <Charts s /> }.into_any() }
            } />
        </section>
    }
}

#[component]
fn Charts(s: State) -> impl IntoView {
    let views = Memo::new(move |_| match s.model.get() {
        ROBUST => vec![
            View::AccuracyByNoise, View::F1ByNoise, View::AucByNoise, View::Objective, View::Accuracy, View::Spread, View::Roc,
        ],
        SCREENED => vec![
            View::TimeByPenalty, View::RateByPenalty, View::VisitsByPenalty, View::Convergence, View::Screening,
            View::Objective, View::Accuracy, View::Spread, View::Roc,
        ],
        SVM | LOGISTIC => vec![View::Loss, View::Accuracy, View::Spread, View::Roc],
        // Với Perceptron, mất mát chính là tỉ lệ sai nên chỉ cần độ chính xác.
        PERCEPTRON => vec![View::Accuracy, View::Spread, View::Roc],
        KNN | TREE => vec![View::Curve, View::Spread, View::Roc],
        _ => vec![View::Spread, View::Roc],
    });
    let both = Memo::new(move |_| duel(s));
    let plain = Memo::new(move |_| noise(s));
    let steps = sweep(s);
    let by_noise = move |name: &str, unit, get: fn(&Score) -> Option<f64>| {
        plain.with(|d| d.as_ref().map_or(Default::default(), |d| d.chart(name, unit, s.radius.get(), get)))
    };
    view! {
        <DuelTable duel=both />
        <NoiseTable s noise=plain />
        <ShakeTest s />
        <div class="charts">
            {move || {
                views
                    .get()
                    .into_iter()
                    .map(|v| {
                        let chart = Memo::new(move |_| match v {
                            View::Convergence => both.with(|d| d.as_ref().map_or(Default::default(), |d| d.convergence())),
                            View::Screening => both.with(|d| d.as_ref().map_or(Default::default(), |d| d.screening())),
                            View::AccuracyByNoise => by_noise("Độ chính xác", Unit::Percent, |s| s.accuracy),
                            View::F1ByNoise => by_noise("F1", Unit::Percent, |s| s.f1),
                            View::AucByNoise => by_noise("AUC", Unit::Plain, |s| s.auc),
                            View::TimeByPenalty => steps.with(|d| time_chart(s, d)),
                            View::RateByPenalty => steps.with(|d| rate_chart(s, d)),
                            View::VisitsByPenalty => steps.with(|d| visits_chart(s, d)),
                            _ => s.snapshot.with(|n| make_chart(s, n, v)),
                        });
                        view! { <LineChart chart /> }
                    })
                    .collect_view()
            }}
        </div>
    }
}

fn make_chart(s: State, n: &Snapshot, v: View) -> Chart {
    let by_epoch = Chart { x_label: "Epoch", x: [0.0, n.epoch.max(10) as f64], ..Default::default() };
    match v {
        View::Objective => {
            let [p, d] = n.objective.clone();
            Chart {
                title: "Mục tiêu gốc và đối ngẫu".into(),
                y: zero_range(&n.objective),
                series: vec![Series::line("Gốc P(w)", "train", p), Series::line("Đối ngẫu D(α)", "test", d)],
                ..by_epoch
            }
        }
        View::Loss => Chart {
            title: n.loss_name.into(),
            y: zero_range(&n.loss),
            series: Series::sets(n.loss.clone()),
            ..by_epoch
        },
        View::Accuracy => Chart {
            title: "Độ chính xác".into(),
            y: accuracy_range(&n.accuracy),
            series: Series::sets(n.accuracy.clone()),
            unit: Unit::Percent,
            ..by_epoch
        },
        View::Curve => {
            let knn = s.model.get() == KNN;
            let end = n.curve[0].last().map_or(1.0, |p| p[0]);
            let used = if knn { s.k.get() } else { s.depth.get() } as f64;
            Chart {
                title: if knn { "Độ chính xác theo K" } else { "Độ chính xác theo độ sâu" }.into(),
                x_label: if knn { "K" } else { "Độ sâu" },
                x: [1.0, end.max(2.0)],
                y: accuracy_range(&n.curve),
                series: Series::sets(n.curve.clone()),
                unit: Unit::Percent,
                marks: vec![used.min(end)],
                ..Default::default()
            }
        }
        View::Spread => {
            let [a, b] = n.spread.clone();
            let half = a.get(1).map_or(1.0, |p| (p[0] - a[0][0]) / 2.0);
            let end = a.last().map_or(1.0, |p| p[0]) + half;
            let bars = |name, style, line| Series { name, style, kind: Kind::Bars, line };
            Chart {
                title: "Phân bố điểm số, học và kiểm tra".into(),
                x_label: "f(x)",
                x_digits: 2,
                x: [-end, end],
                y: zero_range(&n.spread),
                series: vec![bars("Lớp A", "class-a", a), bars("Lớp B", "class-b", b)],
                unit: Unit::Percent,
                marks: if n.margins { vec![-1.0, 0.0, 1.0] } else { vec![0.0] }
                    .into_iter()
                    .filter(|m: &f64| m.abs() < end)
                    .collect(),
                ..Default::default()
            }
        }
        _ => Chart {
            title: "Đường ROC".into(),
            x_label: "Tỉ lệ báo nhầm (FPR)",
            x_digits: 2,
            x: [0.0, 1.0],
            y: [0.0, 1.0],
            series: Series::sets(n.roc.clone()),
            diagonal: true,
            ..Default::default()
        },
    }
}

#[derive(Clone, PartialEq)]
struct Row {
    model: usize,
    stats: [Stats; 2],
}

/// Chạy lần lượt chín mô hình trên cùng một cách chia dữ liệu.
#[component]
fn Compare() -> impl IntoView {
    let s = st();
    let rows = RwSignal::new(Vec::<Row>::new());
    let run = StoredValue::new(0u32);
    Effect::new(move |_| {
        let problem = s.problem.get();
        let specs: Vec<_> = (0..MODELS.len()).map(|m| (s.spec_of(m), s.limit_of(m))).collect();
        let id = run.get_value() + 1;
        run.set_value(id);
        rows.set(Vec::new());
        let Ok(problem) = problem else { return };
        if !problem.plane.both_classes_in_train() {
            return;
        }
        // Mã lượt chạy đổi khi dữ liệu hay tham số đổi, hoặc mất khi bảng bị gỡ.
        let alive = move || run.try_get_value() == Some(id);
        leptos::task::spawn_local(async move {
            TimeoutFuture::new(200).await;
            for (i, (spec, limit)) in specs.into_iter().enumerate() {
                if !alive() {
                    return;
                }
                let mut m = build(spec, Arc::clone(&problem.plane));
                let mut start = engine::now();
                for _ in 0..if m.iterative() { limit } else { 0 } {
                    if m.step() {
                        break;
                    }
                    if engine::now() - start > 8.0 {
                        TimeoutFuture::new(4).await;
                        if !alive() {
                            return;
                        }
                        start = engine::now();
                    }
                }
                let stats = engine::stats(&*m, &problem);
                rows.update(|r| r.push(Row { model: i, stats }));
                TimeoutFuture::new(0).await;
            }
        });
    });
    let has_test = move || s.problem.with(|p| p.as_ref().is_ok_and(|p| !p.plane.test.is_empty()));
    view! {
        <div class="compare">
            <table>
                <thead>
                    <tr>
                        <th scope="col">"Mô hình"</th>
                        <th scope="col">"Học"</th>
                        <th scope="col">"Kiểm tra"</th>
                        <th scope="col">"F1"</th>
                        <th scope="col">"AUC"</th>
                    </tr>
                </thead>
                <tbody>
                    {(0..MODELS.len())
                        .map(|m| {
                            let get = move |f: fn(&Row, usize) -> String| {
                                move || {
                                    let set = has_test() as usize;
                                    rows.with(|r| r.iter().find(|r| r.model == m).map_or("…".into(), |r| f(r, set)))
                                }
                            };
                            view! {
                                <tr class:current=move || s.model.get() == m>
                                    <th scope="row">
                                        <button type="button" on:click=move |_| s.model.set(m)>{MODELS[m]}</button>
                                    </th>
                                    <td>{get(|r, _| percent(r.stats[0].confusion.accuracy()))}</td>
                                    <td>{get(|r, _| percent(r.stats[1].confusion.accuracy()))}</td>
                                    <td>{get(|r, k| percent(r.stats[k].confusion.f1()))}</td>
                                    <td>{get(|r, k| r.stats[k].auc.map_or("–".into(), |a| vn(a, 3)))}</td>
                                </tr>
                            }
                        })
                        .collect_view()}
                </tbody>
            </table>
            <p class="note">
                {move || if has_test() {
                    "Cùng dữ liệu, cùng cách chia, tham số đang đặt ở thẻ Mô hình. F1 và AUC tính trên tập kiểm tra."
                } else {
                    "Không có tập kiểm tra nên F1 và AUC tính trên tập học, dễ lạc quan hơn thực tế."
                }}
            </p>
        </div>
    }
}
