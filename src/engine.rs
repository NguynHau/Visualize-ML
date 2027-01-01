//! Vòng lặp khung hình: cho mô hình học, tính lưới điểm số, vẽ và công bố kết quả.
//!
//! Mỗi khung hình chỉ làm trong khoảng thời gian có hạn nên trang luôn phản hồi,
//! và vòng lặp tự dừng khi không còn việc.

use crate::{
    plot::{Overlay, Plot},
    state::{Answer, Line, Problem, Snapshot, State, Stats, EPOCHS, ROBUST_LIMIT, SPEEDS},
};
use leptos::prelude::*;
use ml::{
    field::Grid,
    metrics::{loss, roc, sigmoid, Confusion, LossKind},
    models::{build, Classifier, Spec, Squash},
    Point,
};
use std::{cell::RefCell, sync::Arc};
use wasm_bindgen::{closure::Closure, JsCast};

const STEP_BUDGET: f64 = 7.0;
const FIELD_BUDGET: f64 = 9.0;
/// Bề rộng tối thiểu nhắm tới của lưới mịn.
const FINE_WIDTH: usize = 480;
const CHART_POINTS: usize = 240;

struct Record {
    epoch: usize,
    objective: Option<[f64; 2]>,
    loss: [f64; 2],
    accuracy: [f64; 2],
}

pub struct Engine {
    state: State,
    plot: Option<Plot>,
    problem: Option<Arc<Problem>>,
    spec: Option<Spec>,
    model: Option<Box<dyn Classifier>>,
    epoch: usize,
    converged: bool,
    history: Vec<Record>,
    curve: [Line; 2],
    grid: Option<Grid>,
    field: Vec<f32>,
    row: usize,
    /// Lưới đang dùng là lưới mịn, tính khi mô hình đã đứng yên.
    fine: bool,
    credit: f64,
    last: Option<f64>,
    query: Option<Point>,
    scheduled: bool,
    single_step: bool,
}

thread_local! {
    static ENGINE: RefCell<Option<Engine>> = const { RefCell::new(None) };
    static TICK: Closure<dyn FnMut(f64)> = Closure::new(|t| {
        with(|e| {
            e.scheduled = false;
            e.frame(t);
        });
    });
}

pub fn init(state: State) {
    ENGINE.with(|e| {
        *e.borrow_mut() = Some(Engine {
            state,
            plot: None,
            problem: None,
            spec: None,
            model: None,
            epoch: 0,
            converged: false,
            history: Vec::new(),
            curve: Default::default(),
            grid: None,
            field: Vec::new(),
            row: 0,
            fine: false,
            credit: 0.0,
            last: None,
            query: None,
            scheduled: false,
            single_step: false,
        });
    });
}

pub fn with<R>(f: impl FnOnce(&mut Engine) -> R) -> Option<R> {
    ENGINE.with(|e| e.borrow_mut().as_mut().map(f))
}

pub fn now() -> f64 {
    web_sys::window().unwrap().performance().unwrap().now()
}

pub fn stats(model: &dyn Classifier, problem: &Problem) -> [Stats; 2] {
    let (s, y) = (model.scores(), &problem.plane.y);
    [&problem.plane.train, &problem.plane.test].map(|idx| Stats {
        confusion: Confusion::new(s, y, idx),
        auc: roc(s, y, idx).map(|r| r.1),
        loss: loss(model.loss_kind(), s, y, idx),
    })
}

/// Tỉ lệ điểm của mỗi lớp rơi vào từng khoảng điểm số, trên cả tập học và tập kiểm tra.
fn spread(scores: &[f64], y: &[u8]) -> [Line; 2] {
    const BINS: usize = 32;
    // Cắt 1% ngoài cùng để vài điểm xa không ép cả biểu đồ vào giữa.
    let mut size: Vec<f64> = scores.iter().map(|s| s.abs()).filter(|s| s.is_finite()).collect();
    size.sort_by(f64::total_cmp);
    let top = size.get(size.len().saturating_sub(1) * 99 / 100).copied().unwrap_or(1.0).max(1e-6);
    let step = 2.0 * top / BINS as f64;
    [0, 1].map(|class| {
        let mut bins = [0.0; BINS];
        let mut total = 0.0;
        for (s, _) in scores.iter().zip(y).filter(|(s, &y)| y == class && s.is_finite()) {
            bins[(((s + top) / step) as usize).min(BINS - 1)] += 1.0;
            total += 1.0;
        }
        bins.iter().enumerate().map(|(i, b)| [(i as f64 + 0.5) * step - top, b / f64::max(total, 1.0)]).collect()
    })
}

impl Engine {
    pub fn attach(&mut self, canvas: web_sys::HtmlCanvasElement) {
        let mut plot = Plot::new(canvas);
        plot.dark = self.state.dark.get_untracked();
        if let Some(p) = &self.problem {
            plot.fit(p.bounds);
        }
        self.plot = Some(plot);
        self.refresh_field();
    }

    pub fn schedule(&mut self) {
        if !self.scheduled {
            self.scheduled = true;
            TICK.with(|t| {
                let _ = web_sys::window().unwrap().request_animation_frame(t.as_ref().unchecked_ref());
            });
        }
    }

    pub fn resize(&mut self) {
        if self.plot.as_mut().is_some_and(Plot::resize) {
            self.refresh_field();
        }
    }

    pub fn set_dark(&mut self, dark: bool) {
        if let Some(p) = &mut self.plot {
            p.dark = dark;
            p.points_changed();
        }
        self.row = 0;
        self.schedule();
    }

    pub fn redraw(&mut self) {
        self.schedule();
    }

    /// Nhận bài toán và siêu tham số mới. Chỉ học lại khi có gì đó thật sự đổi.
    pub fn configure(&mut self, problem: Result<Arc<Problem>, String>, spec: Spec) {
        let Ok(problem) = problem else {
            self.problem = None;
            self.model = None;
            self.spec = None;
            self.publish();
            self.schedule();
            return;
        };
        let same = self.problem.as_ref().is_some_and(|p| Arc::ptr_eq(p, &problem));
        if same && self.spec == Some(spec) {
            return;
        }
        // Đổi K không cần tìm lại láng giềng.
        if let (true, Some(Spec::Knn { metric: a, .. }), Spec::Knn { k, metric: b }, Some(m)) =
            (same, self.spec, spec, &mut self.model)
        {
            if a == b {
                m.set_k(k);
                self.spec = Some(spec);
                self.publish();
                self.refresh_field();
                return;
            }
        }
        if !same {
            if let Some(p) = &mut self.plot {
                p.fit(problem.bounds);
            }
            // Giữ điểm truy vấn khi chỉ chấm thêm điểm, bỏ khi dữ liệu khác hẳn.
            if self.problem.as_ref().is_none_or(|p| p.bounds != problem.bounds) {
                self.query = None;
            }
            self.problem = Some(problem);
        }
        self.spec = Some(spec);
        self.restart(true);
    }

    /// Tạo lại mô hình từ đầu.
    pub fn restart(&mut self, play: bool) {
        self.epoch = 0;
        self.converged = false;
        self.credit = 0.0;
        self.last = None;
        self.history.clear();
        self.curve = Default::default();
        self.model = match (&self.problem, self.spec) {
            (Some(p), Some(spec)) if p.plane.both_classes_in_train() => Some(build(spec, p.plane.clone())),
            _ => None,
        };
        if let Some(m) = &self.model {
            let has_test = self.problem.as_ref().is_some_and(|p| !p.plane.test.is_empty());
            if let Some(c) = m.curve() {
                self.curve = [1, 2].map(|k| c.iter().map(|r| [r[0], r[k]]).collect());
                if !has_test {
                    self.curve[1].clear();
                }
            }
        }
        let iterative = self.model.as_ref().is_some_and(|m| m.iterative());
        self.state.playing.set(play && iterative);
        self.record();
        self.refresh_field();
    }

    fn max_epoch(&self) -> usize {
        if matches!(self.spec, Some(Spec::Robust { .. })) {
            return ROBUST_LIMIT;
        }
        EPOCHS[self.state.epochs.get_untracked()]
    }

    fn finished(&self) -> bool {
        self.converged || self.epoch >= self.max_epoch()
    }

    pub fn toggle_play(&mut self) {
        if self.state.playing.get_untracked() {
            self.state.playing.set(false);
            return;
        }
        if self.finished() {
            self.restart(true);
        } else {
            self.last = None;
            self.state.playing.set(true);
        }
        self.schedule();
    }

    pub fn step_once(&mut self) {
        self.state.playing.set(false);
        self.single_step = true;
        self.schedule();
    }

    /// Số epoch tối đa vừa đổi: cập nhật trạng thái mà không học lại.
    pub fn limit_changed(&mut self) {
        if self.epoch > self.max_epoch() {
            self.restart(true);
        } else {
            if !self.finished() && self.model.as_ref().is_some_and(|m| m.iterative()) {
                self.last = None;
                self.state.playing.set(true);
            }
            self.schedule();
        }
    }

    fn refresh_field(&mut self) {
        self.set_grid(false);
    }

    /// Lúc học dùng lưới vừa đủ để giữ nhịp khung hình, đứng yên thì vẽ lại bằng lưới mịn.
    fn set_grid(&mut self, fine: bool) {
        self.row = 0;
        self.fine = fine;
        self.grid = match (&self.model, &self.plot) {
            (Some(m), Some(p)) => {
                let (w, h) = m.resolution();
                let k = if fine { FINE_WIDTH.div_ceil(w).min(3) } else { 1 };
                let (w, h) = (w * k, h * k);
                Some(Grid { w, h, view: p.view })
            }
            _ => None,
        };
        self.field.clear();
        self.field.resize(self.grid.map_or(0, |g| g.w * g.h), 0.0);
        if self.grid.is_none() {
            if let Some(p) = &mut self.plot {
                p.clear_field();
            }
        }
        self.schedule();
    }

    fn record(&mut self) {
        let (Some(m), Some(p)) = (&self.model, &self.problem) else { return };
        if !m.iterative() {
            return;
        }
        let (s, y) = (m.scores(), &p.plane.y);
        let sets = [&p.plane.train, &p.plane.test];
        self.history.push(Record {
            epoch: self.epoch,
            objective: m.objective(),
            loss: sets.map(|i| loss(m.loss_kind(), s, y, i)),
            accuracy: sets.map(|i| Confusion::new(s, y, i).accuracy().unwrap_or(f64::NAN)),
        });
    }

    fn advance(&mut self) {
        if let Some(m) = &mut self.model {
            self.converged = m.step();
            self.epoch += 1;
        }
        self.record();
    }

    fn frame(&mut self, t: f64) {
        let start = now();
        let mut learned = false;
        if std::mem::take(&mut self.single_step) && self.model.is_some() && !self.finished() {
            self.advance();
            learned = true;
        }
        if self.state.playing.get_untracked() {
            if self.model.is_some() && !self.finished() {
                // Tốc độ tính theo giây nên như nhau trên màn hình 60 Hz và 144 Hz.
                let dt = self.last.map_or(1.0 / 60.0, |l| ((t - l) / 1000.0).clamp(0.0, 0.1));
                match SPEEDS[self.state.speed.get_untracked()] {
                    Some(rate) => {
                        // Bộ giải Robust SVM có thể cần hàng nghìn epoch ở đoạn cuối nên chạy nhanh dần.
                        let robust = matches!(self.spec, Some(Spec::Robust { .. }));
                        let ramp = if robust { (self.epoch as f64 / 60.0).max(1.0) } else { 1.0 };
                        self.credit += rate * ramp * dt;
                    }
                    None => self.credit = f64::INFINITY,
                }
                while self.credit >= 1.0 && !self.finished() {
                    self.advance();
                    self.credit -= 1.0;
                    learned = true;
                    if now() - start > STEP_BUDGET {
                        self.credit = self.credit.min(1.0);
                        break;
                    }
                }
                if !self.credit.is_finite() {
                    self.credit = 0.0;
                }
            }
            self.last = Some(t);
            if self.finished() || self.model.is_none() {
                self.state.playing.set(false);
            }
        }
        if learned {
            if self.fine {
                self.refresh_field();
            }
            self.row = 0;
        }

        let field_start = now();
        let mut completed = false;
        if let (Some(m), Some(g)) = (&mut self.model, self.grid) {
            if self.row < g.h {
                while self.row < g.h {
                    let j = self.row;
                    m.fill_row(&g, j, &mut self.field[j * g.w..(j + 1) * g.w]);
                    self.row += 1;
                    // Mô hình đang học phải xong cả lưới trong khung hình, nếu không biên bị cắt khúc.
                    if (self.fine || !m.iterative()) && now() - field_start > FIELD_BUDGET {
                        break;
                    }
                }
                completed = self.row == g.h;
            }
            if completed {
                if let Some(p) = &mut self.plot {
                    let margins = matches!(m.loss_kind(), LossKind::Hinge | LossKind::RobustHinge(_));
                    p.set_field(&self.field, g, m.squash(), margins);
                }
            }
        }

        if completed && !self.fine && !self.state.playing.get_untracked() {
            self.set_grid(true);
        }

        self.paint();
        self.publish();
        let busy = self.grid.is_some_and(|g| self.row < g.h);
        if self.state.playing.get_untracked() || busy {
            self.schedule();
        }
    }

    fn query_point(&self) -> Option<Point> {
        let knn = matches!(self.spec, Some(Spec::Knn { .. }));
        // KNN luôn có một điểm truy vấn để thấy được các láng giềng.
        self.query.or_else(|| {
            let v = self.plot.as_ref()?.view;
            knn.then_some([(v.x0 + v.x1) / 2.0, (v.y0 + v.y1) / 2.0])
        })
    }

    fn paint(&mut self) {
        let query = self.query_point();
        let Some(plot) = &mut self.plot else { return };
        let empty;
        let problem = match &self.problem {
            Some(p) => p,
            None => {
                empty = Arc::new(Problem {
                    plane: Default::default(),
                    explained: Vec::new(),
                    bounds: crate::state::DRAW_VIEW,
                    names: Default::default(),
                    axes: Default::default(),
                });
                plot.points_changed();
                &empty
            }
        };
        let margin_points = self.model.as_ref().map_or(Vec::new(), |m| m.margin_points());
        let overlay = Overlay {
            margin_points: &margin_points,
            margin_radius: self.model.as_ref().map_or(0.0, |m| m.margin_radius()),
            robust: matches!(self.spec, Some(Spec::Robust { .. })),
            screening: self.model.as_ref().and_then(|m| m.screening(&plot.view)),
            query: query.map(|q| (q, self.model.as_ref().map(|m| (m.score(q) > 0.0) as usize))),
            neighbors: query.and_then(|q| self.model.as_ref()?.neighbors(q)),
        };
        plot.draw(problem, &overlay);
    }

    fn publish(&self) {
        let (Some(m), Some(p)) = (&self.model, &self.problem) else {
            self.state.snapshot.set(Snapshot::default());
            self.state.answer.set(None);
            return;
        };
        let has_test = !p.plane.test.is_empty();
        let stride = self.history.len().div_ceil(CHART_POINTS).max(1);
        let series = |both: bool, f: &dyn Fn(&Record) -> [f64; 2]| {
            [0, 1].map(|k| -> Line {
                if k == 1 && !both {
                    return Vec::new();
                }
                let last = self.history.len().saturating_sub(1);
                self.history
                    .iter()
                    .enumerate()
                    .filter(|(i, _)| i % stride == 0 || *i == last)
                    .map(|(_, r)| [r.epoch as f64, f(r)[k]])
                    .collect()
            })
        };
        let curves = [&p.plane.train, &p.plane.test]
            .map(|idx| roc(m.scores(), &p.plane.y, idx).map_or(Vec::new(), |r| r.0));
        let snapshot = Snapshot {
            ready: true,
            iterative: m.iterative(),
            finished: self.finished(),
            converged: self.converged,
            epoch: self.epoch,
            loss_name: m.loss_kind().name(),
            stats: stats(&**m, p),
            summary: m.summary(),
            objective: if m.objective().is_some() {
                series(true, &|r| r.objective.unwrap_or_default())
            } else {
                Default::default()
            },
            loss: series(has_test, &|r| r.loss),
            accuracy: series(has_test, &|r| r.accuracy),
            roc: curves,
            curve: self.curve.clone(),
            spread: spread(m.scores(), &p.plane.y),
            margins: matches!(m.loss_kind(), LossKind::Hinge | LossKind::RobustHinge(_)),
            rho: m.margin_radius(),
        };
        if self.state.snapshot.with_untracked(|s| *s != snapshot) {
            self.state.snapshot.set(snapshot);
        }
        let answer = self.query_point().map(|q| {
            let score = m.score(q);
            Answer {
                at: q,
                class: (score > 0.0) as usize,
                score,
                prob: (m.squash() == Squash::Logit).then(|| sigmoid(score)).or_else(|| {
                    // Tỉ lệ phiếu của KNN và tỉ lệ lớp B trong lá của cây.
                    (!m.iterative()).then_some((score + 1.0) / 2.0)
                }),
            }
        });
        if self.state.answer.with_untracked(|a| *a != answer) {
            self.state.answer.set(answer);
        }
    }

    pub fn locate(&self, x: f64, y: f64) -> Option<Point> {
        self.plot.as_ref().map(|p| p.point_at(x, y))
    }

    pub fn ask(&mut self, p: Point) {
        self.query = Some(p);
        self.schedule();
    }

    /// Dời điểm truy vấn bằng phím mũi tên, mỗi lần 2% bề rộng vùng vẽ.
    pub fn nudge(&mut self, dx: f64, dy: f64) {
        let Some(v) = self.plot.as_ref().map(|p| p.view) else { return };
        let step = 0.02 * (v.x1 - v.x0);
        let q = self.query_point().unwrap_or([(v.x0 + v.x1) / 2.0, (v.y0 + v.y1) / 2.0]);
        self.ask([(q[0] + dx * step).clamp(v.x0, v.x1), (q[1] + dy * step).clamp(v.y0, v.y1)]);
    }

    pub fn png(&self) -> Option<String> {
        self.plot.as_ref()?.canvas.to_data_url().ok()
    }
}
