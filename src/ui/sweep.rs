//! Chạy Robust SVM có và không có sàng lọc với mọi giá trị C để thấy C ảnh hưởng thế nào tới lợi ích của sàng lọc.

use super::{chart::*, duel::timed};
use crate::state::*;
use gloo_timers::future::TimeoutFuture;
use leptos::prelude::*;
use ml::models::{Robust, Spec};

/// Kết quả với một giá trị C; cặp số là không sàng lọc rồi có sàng lọc.
#[derive(Clone, Copy, PartialEq)]
pub struct Step {
    time: [f64; 2],
    visits: [f64; 2],
    /// Tỉ lệ mẫu thuộc R và S lúc dừng.
    sets: [f64; 2],
}

/// Tính dần từng giá trị C để trang vẫn phản hồi; chạy lại khi dữ liệu hoặc tham số khác C đổi.
pub fn sweep(s: State) -> RwSignal<Vec<Step>> {
    let steps = RwSignal::new(Vec::new());
    let run = StoredValue::new(0u32);
    let setup = Memo::new(move |_| match s.spec_of(SCREENED) {
        Spec::Robust { t, tol, rounds, .. } if s.model.get() == SCREENED => Some((t, tol, rounds)),
        _ => None,
    });
    Effect::new(move |_| {
        let (setup, problem) = (setup.get(), s.problem.get());
        let id = run.get_value() + 1;
        run.set_value(id);
        let (Some((t, tol, rounds)), Ok(problem)) = (setup, problem) else { return steps.set(Vec::new()) };
        if !problem.plane.both_classes_in_train() {
            return steps.set(Vec::new());
        }
        // Mã lượt chạy đổi khi có tham số mới, hoặc mất khi biểu đồ bị gỡ.
        let alive = move || run.try_get_value() == Some(id);
        leptos::task::spawn_local(async move {
            TimeoutFuture::new(250).await;
            let mut out = Vec::new();
            for c in PENALTIES {
                let make = |k: usize| Robust::new(problem.plane.clone(), c, t, tol, if k == 1 { rounds } else { None });
                let mut counts = [0; 3];
                let mut step = Step { time: [0.0; 2], visits: [0.0; 2], sets: [0.0; 2] };
                for k in [0, 1] {
                    TimeoutFuture::new(0).await;
                    if !alive() {
                        return;
                    }
                    step.visits[k] = make(k).solve(ROBUST_LIMIT, |m| counts = m.counts).visits as f64;
                    step.time[k] = timed(|| make(k));
                }
                let n = problem.plane.train.len() as f64;
                step.sets = [counts[0] as f64 / n, counts[1] as f64 / n];
                out.push(step);
            }
            if alive() {
                steps.set(out);
            }
        });
    });
    steps
}

fn by_penalty(s: State, title: &str, unit: Unit, series: Vec<Series>) -> Chart {
    let lines: Vec<Line> = series.iter().map(|s| s.line.clone()).collect();
    Chart {
        title: title.into(),
        x_label: "C",
        x: [0.0, (PENALTIES.len() - 1) as f64],
        x_names: PENALTIES.iter().map(|c| c.to_string().replace('.', ",")).collect(),
        y: if unit == Unit::Percent { [0.0, 1.0] } else { log_range(&lines) },
        unit,
        series,
        marks: vec![s.penalty.get() as f64],
        ..Default::default()
    }
}

/// Trọn các lũy thừa của 10 bao quanh số liệu, vì C lớn có thể cần thời gian gấp hàng chục lần C nhỏ.
fn log_range(lines: &[Line]) -> [f64; 2] {
    let values = || lines.iter().flatten().map(|p| p[1]);
    let low = values().fold(f64::INFINITY, f64::min);
    if !low.is_finite() {
        return [0.0, 1.0];
    }
    [low.floor(), values().fold(low, f64::max).ceil().max(low.floor() + 1.0)]
}

fn line(steps: &[Step], get: impl Fn(&Step) -> f64) -> Line {
    steps.iter().enumerate().map(|(i, s)| [i as f64, get(s)]).collect()
}

pub fn time_chart(s: State, steps: &[Step]) -> Chart {
    by_penalty(s, "Thời gian giải theo C (ms, thang log)", Unit::Log, vec![
        Series::line("Robust SVM", "test", line(steps, |s| s.time[0].log10())),
        Series::line("+ Safe screening", "train", line(steps, |s| s.time[1].log10())),
    ])
}

pub fn visits_chart(s: State, steps: &[Step]) -> Chart {
    by_penalty(s, "Lượt tính mẫu theo C (thang log)", Unit::Log, vec![
        Series::line("Robust SVM", "test", line(steps, |s| s.visits[0].log10())),
        Series::line("+ Safe screening", "train", line(steps, |s| s.visits[1].log10())),
    ])
}

pub fn rate_chart(s: State, steps: &[Step]) -> Chart {
    by_penalty(s, "Tỉ lệ sàng lọc theo C", Unit::Percent, vec![
        Series::line("Tổng R + S", "train", line(steps, |s| s.sets[0] + s.sets[1])),
        Series::line("R: loại", "set-r", line(steps, |s| s.sets[0])),
        Series::line("S: α = C", "set-s", line(steps, |s| s.sets[1])),
    ])
}
