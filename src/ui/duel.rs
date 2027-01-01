//! Giải cùng một bài toán Robust SVM bằng cả hai cách rồi đối chiếu nghiệm và khối lượng tính.

use super::chart::*;
use crate::{engine, state::*};
use leptos::prelude::*;
use ml::models::{Moment, Robust, Solution, Spec};
use std::sync::Arc;

const POINTS: usize = 240;

#[derive(Clone, PartialEq)]
pub struct Duel {
    /// Phần tử 0 giải đủ mọi mẫu, phần tử 1 có sàng lọc.
    solved: [Solution; 2],
    /// Thời gian giải trung bình, tính bằng mili giây.
    time: [f64; 2],
    tol: f64,
    /// log₁₀ của khoảng cách đối ngẫu theo nghìn lượt tính mẫu.
    gap: [Line; 2],
    /// Số mẫu trong R, S, F theo epoch của lần giải có sàng lọc.
    sets: [Line; 3],
    /// ‖Δw‖ và số điểm hai nghiệm phân loại khác nhau.
    off: f64,
    flipped: usize,
    points: usize,
}

pub fn duel(s: State) -> Option<Arc<Duel>> {
    if !matches!(s.model.get(), ROBUST | SCREENED) {
        return None;
    }
    let problem = s.problem.get().ok()?;
    let plane = &problem.plane;
    if !plane.both_classes_in_train() {
        return None;
    }
    let Spec::Robust { c, t, tol, rounds } = s.spec_of(SCREENED) else { return None };
    let make = |k: usize| Robust::new(plane.clone(), c, t, tol, if k == 1 { rounds } else { None });
    let mut logs: [Vec<Moment>; 2] = Default::default();
    let solved = [0, 1].map(|k| make(k).solve(ROBUST_LIMIT, |m| logs[k].push(m)));
    let time = [0, 1].map(|k| {
        // Đồng hồ trình duyệt chỉ chính xác cỡ 0,1 ms nên lặp lại rồi lấy trung bình.
        let (start, mut runs) = (engine::now(), 0);
        loop {
            make(k).solve(ROBUST_LIMIT, |_| ());
            runs += 1;
            let spent = engine::now() - start;
            if spent > 5.0 {
                return spent / runs as f64;
            }
        }
    });
    let keep = |log: &[Moment], i: usize| i.is_multiple_of(log.len().div_ceil(POINTS)) || i + 1 == log.len();
    let gap = [0, 1].map(|k| {
        let log = &logs[k];
        (0..log.len())
            .filter(|&i| keep(log, i) || log[i].ball.is_some())
            .map(|i| [log[i].visits as f64 / 1000.0, log[i].gap.max(1e-12).log10()])
            .collect()
    });
    let mut sets: [Line; 3] = Default::default();
    let mut last = [0, 0, plane.train.len()];
    for (i, m) in logs[1].iter().enumerate() {
        let changed = m.counts != last;
        if i == 0 || keep(&logs[1], i) || changed {
            for (k, line) in sets.iter_mut().enumerate() {
                // Kết luận có hiệu lực ngay tại epoch đó nên vẽ thành bậc.
                if changed || i == 0 {
                    line.push([m.epoch as f64 - if i == 0 { 1.0 } else { 0.01 }, last[k] as f64]);
                }
                line.push([m.epoch as f64, m.counts[k] as f64]);
            }
        }
        last = m.counts;
    }
    let f = |w: [f64; 2], p: [f64; 2]| w[0] * p[0] + w[1] * p[1] > 0.0;
    let [a, b] = [solved[0].w, solved[1].w];
    Some(Arc::new(Duel {
        off: (a[0] - b[0]).hypot(a[1] - b[1]),
        flipped: plane.p.iter().filter(|&&p| f(a, p) != f(b, p)).count(),
        points: plane.p.len(),
        solved,
        time,
        tol,
        gap,
        sets,
    }))
}

impl Duel {
    pub fn convergence(&self) -> Chart {
        let end = self.gap.iter().filter_map(|l| l.last()).map(|p| p[0]).fold(0.1, f64::max);
        let values = || self.gap.iter().flatten().map(|p| p[1]);
        let low = values().fold(self.tol.log10(), f64::min).floor();
        Chart {
            title: "Hội tụ: khoảng cách đối ngẫu P − D".into(),
            x_label: "Nghìn lượt tính mẫu",
            x_digits: if end < 10.0 { 2 } else { 0 },
            x: [0.0, end],
            y: [low, values().fold(0.0, f64::max).ceil()],
            unit: Unit::Log,
            series: vec![
                Series::line("Giải đủ", "test", self.gap[0].clone()),
                Series::line("Có sàng lọc", "train", self.gap[1].clone()),
            ],
            level: Some(self.tol.log10()),
            ..Default::default()
        }
    }

    pub fn screening(&self) -> Chart {
        let [r, s, f] = self.sets.clone();
        let n = self.sets.iter().filter_map(|l| l.first()).map(|p| p[1]).sum::<f64>().max(1.0);
        let base = |lines: &[&Line]| -> Vec<f64> {
            (0..r.len()).map(|i| lines.iter().map(|l| l[i][1]).sum()).collect()
        };
        let (under_s, under_r) = (base(&[&f]), base(&[&f, &s]));
        let stack = |name, style, line, floor| Series { name, style, kind: Kind::Stack(floor), line };
        Chart {
            title: "Số mẫu còn phải tính".into(),
            x_label: "Epoch",
            x: [0.0, r.last().map_or(1.0, |p| p[0]).max(1.0)],
            y: [0.0, n],
            unit: Unit::Count,
            series: vec![
                stack("R: loại", "set-r", r.clone(), under_r),
                stack("S: α = C", "set-s", s.clone(), under_s),
                stack("F: còn tính", "set-f", f.clone(), vec![0.0; f.len()]),
            ],
            ..Default::default()
        }
    }
}

/// Bảng đối chiếu hai nghiệm.
#[component]
pub fn DuelTable(#[prop(into)] duel: Signal<Option<Arc<Duel>>>) -> impl IntoView {
    move || {
        duel.get().map(|d| {
            let row = |name: &'static str, f: &dyn Fn(usize) -> String| {
                view! { <tr><th scope="row">{name}</th><td>{f(0)}</td><td>{f(1)}</td></tr> }
            };
            let s = &d.solved;
            let less = 1.0 - s[1].visits as f64 / s[0].visits.max(1) as f64;
            let work = if less >= 0.0 {
                format!("Safe screening cần ít hơn {} lượt tính mẫu.", percent(Some(less)))
            } else {
                format!("Với cấu hình này sàng lọc không có lợi: thêm {} lượt tính mẫu.", percent(Some(-less)))
            };
            let stuck = s.iter().any(|s| !s.converged);
            view! {
                <div class="duel">
                    <h3>"Đối chiếu hai nghiệm"</h3>
                    <table>
                        <thead>
                            <tr><td></td><th scope="col">"Robust SVM"</th><th scope="col">"+ Safe screening"</th></tr>
                        </thead>
                        <tbody>
                            {row("w₁", &|k| vn(s[k].w[0], 7))}
                            {row("w₂", &|k| vn(s[k].w[1], 7))}
                            {row("Mục tiêu P(w)", &|k| vn(s[k].primal, 7))}
                            {row("Số epoch", &|k| s[k].epochs.to_string())}
                            {row("Lượt tính mẫu", &|k| s[k].visits.to_string())}
                            {row("Thời gian giải", &|k| format!("{} ms", vn(d.time[k], 2)))}
                        </tbody>
                    </table>
                    <p class="note">
                        {if stuck { "Chưa đạt ngưỡng dừng nên hai nghiệm có thể lệch thêm. " } else { "" }}
                        "Hai nghiệm lệch "<b>"‖Δw‖ = "{scientific(d.off)}</b>
                        {format!(
                            " (cận lý thuyết {}), {} / {} điểm bị phân loại khác nhau. {work}",
                            scientific(s[0].radius() + s[1].radius()),
                            d.flipped,
                            d.points,
                        )}
                    </p>
                </div>
            }
        })
    }
}
