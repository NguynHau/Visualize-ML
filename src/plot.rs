//! Vẽ mặt phẳng dữ liệu: vùng quyết định, đường biên, điểm và điểm truy vấn.

use crate::state::Problem;
use ml::{
    field::{contour, polylines, Grid, View},
    models::{Metric, Neighbors, Screening, Squash, Verdict},
    Point,
};
use std::f64::consts::TAU;
use wasm_bindgen::{Clamped, JsCast};
use web_sys::{CanvasRenderingContext2d as Ctx, HtmlCanvasElement as Canvas, ImageData};

pub struct Palette {
    bg: &'static str,
    grid: &'static str,
    ink: &'static str,
    dim: &'static str,
    pub class: [&'static str; 2],
    rgb: [[u8; 3]; 2],
    /// Đường LB = 1 và UB = 1 của sàng lọc.
    bounds: [&'static str; 2],
}

pub const LIGHT: Palette = Palette {
    bg: "#ffffff",
    grid: "rgba(0,0,0,0.05)",
    ink: "#16161a",
    dim: "#5c5f63",
    class: ["#2a78d6", "#e34948"],
    rgb: [[42, 120, 214], [227, 73, 72]],
    bounds: ["#0f766e", "#b4520f"],
};
pub const DARK: Palette = Palette {
    bg: "#191b1b",
    grid: "rgba(255,255,255,0.06)",
    ink: "#f6f6f8",
    dim: "#a9adad",
    class: ["#3987e5", "#e66767"],
    rgb: [[57, 135, 229], [230, 103, 103]],
    bounds: ["#4fd1c0", "#f0a35e"],
};

const LEFT: f64 = 46.0;
const RIGHT: f64 = 14.0;
const TOP: f64 = 14.0;
const BOTTOM: f64 = 42.0;

fn new_canvas() -> (Canvas, Ctx) {
    let doc = web_sys::window().unwrap().document().unwrap();
    let c: Canvas = doc.create_element("canvas").unwrap().unchecked_into();
    let ctx = context(&c);
    (c, ctx)
}

fn context(c: &Canvas) -> Ctx {
    c.get_context("2d").unwrap().unwrap().unchecked_into()
}

pub struct Plot {
    pub canvas: Canvas,
    ctx: Ctx,
    heat: (Canvas, Ctx),
    points: (Canvas, Ctx),
    points_stale: bool,
    /// Chấm nhỏ để vùng nhiễu hẹp vẫn lộ ra quanh điểm.
    small: bool,
    verdicts: Option<Vec<Verdict>>,
    heat_grid: Option<Grid>,
    lines: Vec<(f32, Vec<Vec<[f32; 2]>>)>,
    size: [f64; 2],
    dpr: f64,
    bounds: View,
    pub view: View,
    pub dark: bool,
}

/// Các phần có thể đổi ở mỗi khung hình.
pub struct Overlay<'a> {
    pub margin_points: &'a [usize],
    pub margin_radius: f64,
    pub robust: bool,
    pub screening: Option<Screening>,
    pub query: Option<(Point, Option<usize>)>,
    pub neighbors: Option<Neighbors>,
}

impl Plot {
    pub fn new(canvas: Canvas) -> Self {
        let view = crate::state::DRAW_VIEW;
        let mut p = Plot {
            ctx: context(&canvas),
            canvas,
            heat: new_canvas(),
            points: new_canvas(),
            points_stale: true,
            small: false,
            verdicts: None,
            heat_grid: None,
            lines: Vec::new(),
            size: [0.0; 2],
            dpr: 1.0,
            bounds: view,
            view,
            dark: false,
        };
        p.resize();
        p
    }

    fn palette(&self) -> &'static Palette {
        if self.dark { &DARK } else { &LIGHT }
    }

    fn inner(&self) -> [f64; 2] {
        [(self.size[0] - LEFT - RIGHT).max(10.0), (self.size[1] - TOP - BOTTOM).max(10.0)]
    }

    /// Trả về `true` nếu kích thước thật sự đổi.
    pub fn resize(&mut self) -> bool {
        let size = [self.canvas.client_width() as f64, self.canvas.client_height() as f64];
        let dpr = web_sys::window().unwrap().device_pixel_ratio().clamp(2.0, 3.0);
        if size == self.size && dpr == self.dpr {
            return false;
        }
        // Màn hình thường cũng vẽ gấp đôi rồi thu lại để nét và chữ sắc hơn.
        self.size = size;
        self.dpr = dpr;
        for c in [&self.canvas, &self.points.0] {
            c.set_width((size[0] * dpr).round() as u32);
            c.set_height((size[1] * dpr).round() as u32);
        }
        self.fit(self.bounds);
        true
    }

    /// Nới khung bao cho khớp tỉ lệ màn hình, giữ một đơn vị trên hai trục dài bằng nhau.
    pub fn fit(&mut self, b: View) {
        self.bounds = b;
        let [w, h] = self.inner();
        let scale = (w / (b.x1 - b.x0)).min(h / (b.y1 - b.y0));
        let (cx, cy) = ((b.x0 + b.x1) / 2.0, (b.y0 + b.y1) / 2.0);
        let (rx, ry) = (w / scale / 2.0, h / scale / 2.0);
        self.view = View { x0: cx - rx, x1: cx + rx, y0: cy - ry, y1: cy + ry };
        self.points_stale = true;
        self.clear_field();
    }

    pub fn clear_field(&mut self) {
        self.heat_grid = None;
        self.lines.clear();
    }

    pub fn points_changed(&mut self) {
        self.points_stale = true;
    }

    fn to_px(&self, p: Point) -> [f64; 2] {
        let [w, h] = self.inner();
        let v = &self.view;
        [LEFT + (p[0] - v.x0) / (v.x1 - v.x0) * w, TOP + (v.y1 - p[1]) / (v.y1 - v.y0) * h]
    }

    pub fn point_at(&self, x: f64, y: f64) -> Point {
        let [w, h] = self.inner();
        let v = &self.view;
        [
            v.x0 + ((x - LEFT) / w).clamp(0.0, 1.0) * (v.x1 - v.x0),
            v.y1 - ((y - TOP) / h).clamp(0.0, 1.0) * (v.y1 - v.y0),
        ]
    }

    /// Nhận lưới điểm số đã tính xong: tô ảnh nhiệt và tách đường đồng mức.
    pub fn set_field(&mut self, field: &[f32], grid: Grid, squash: Squash, margins: bool) {
        let rgb = self.palette().rgb;
        let strength = if self.dark { 96.0 } else { 70.0 };
        let mut px = Vec::with_capacity(field.len() * 4);
        for &s in field {
            let c = squash.apply(s);
            let color = rgb[(c > 0.0) as usize];
            px.extend([color[0], color[1], color[2], (8.0 + strength * c.abs()).round() as u8]);
        }
        let (w, h) = (grid.w as u32, grid.h as u32);
        if self.heat.0.width() != w || self.heat.0.height() != h {
            self.heat.0.set_width(w);
            self.heat.0.set_height(h);
        }
        if let Ok(img) = ImageData::new_with_u8_clamped_array_and_sh(Clamped(&px), w, h) {
            let _ = self.heat.1.put_image_data(&img, 0.0, 0.0);
        }
        let levels: &[f32] = if margins { &[-1.0, 1.0, 0.0] } else { &[0.0] };
        self.lines = levels.iter().map(|&l| (l, polylines(&contour(field, grid.w, grid.h, l)))).collect();
        self.heat_grid = Some(grid);
    }

    pub fn draw(&mut self, problem: &Problem, o: &Overlay) {
        let verdicts = o.screening.as_ref().map(|s| &s.verdicts);
        if self.verdicts.as_ref() != verdicts {
            self.verdicts = verdicts.cloned();
            self.points_stale = true;
        }
        if self.small != o.robust {
            self.small = o.robust;
            self.points_stale = true;
        }
        if self.points_stale {
            self.draw_points(problem);
            self.points_stale = false;
        }
        let pal = self.palette();
        let [w, h] = self.inner();
        let ctx = &self.ctx;
        let _ = ctx.set_transform(self.dpr, 0.0, 0.0, self.dpr, 0.0, 0.0);
        ctx.set_fill_style_str(pal.bg);
        ctx.fill_rect(0.0, 0.0, self.size[0], self.size[1]);

        ctx.save();
        self.frame_path(w, h);
        ctx.clip();
        if let Some(g) = self.heat_grid {
            ctx.set_image_smoothing_enabled(true);
            let _ = js_sys::Reflect::set(ctx, &"imageSmoothingQuality".into(), &"high".into());
            // Tâm điểm ảnh ngoài cùng nằm đúng mép vùng vẽ.
            let _ = ctx.draw_image_with_html_canvas_element_and_sw_and_sh_and_dx_and_dy_and_dw_and_dh(
                &self.heat.0, 0.5, 0.5, g.w as f64 - 1.0, g.h as f64 - 1.0, LEFT, TOP, w, h,
            );
        }
        ctx.restore();
        self.draw_axes(problem);

        ctx.save();
        self.frame_path(w, h);
        ctx.clip();
        if let Some(g) = self.heat_grid {
            let (sx, sy) = (w / (g.w - 1) as f64, h / (g.h - 1) as f64);
            ctx.set_line_join("round");
            ctx.set_stroke_style_str(pal.ink);
            for (level, lines) in &self.lines {
                let solid = *level == 0.0;
                ctx.set_line_width(if solid { 1.75 } else { 1.0 });
                self.set_dash(if solid { &[] } else { &[4.0, 4.0] });
                ctx.begin_path();
                for line in lines {
                    for (i, p) in line.iter().enumerate() {
                        let (x, y) = (LEFT + p[0] as f64 * sx, TOP + p[1] as f64 * sy);
                        if i == 0 { ctx.move_to(x, y) } else { ctx.line_to(x, y) }
                    }
                }
                ctx.stroke();
            }
            self.set_dash(&[]);
        }
        if let Some(s) = &o.screening {
            self.draw_bounds(s);
        }
        if o.margin_radius > 0.0 {
            self.draw_discs(problem, o.margin_radius);
        } else if !o.margin_points.is_empty() {
            ctx.begin_path();
            for &i in o.margin_points {
                let [x, y] = self.to_px(problem.plane.p[i]);
                ctx.move_to(x + 5.5, y);
                let _ = ctx.arc(x, y, 5.5, 0.0, TAU);
            }
            ctx.set_line_width(0.75);
            ctx.set_global_alpha(0.7);
            ctx.set_stroke_style_str(pal.dim);
            ctx.stroke();
            ctx.set_global_alpha(1.0);
        }
        let _ = ctx.draw_image_with_html_canvas_element_and_dw_and_dh(
            &self.points.0, 0.0, 0.0, self.size[0], self.size[1],
        );
        if let Some((q, class)) = o.query {
            self.draw_query(problem, q, class, o.neighbors.as_ref());
        }
        ctx.restore();
    }

    /// Khung vùng vẽ, bo góc nhẹ.
    fn frame_path(&self, w: f64, h: f64) {
        self.ctx.begin_path();
        let _ = self.ctx.round_rect_with_f64(LEFT, TOP, w, h, 8.0);
    }

    fn set_dash(&self, pattern: &[f64]) {
        let dash: js_sys::Array = pattern.iter().map(|&v| wasm_bindgen::JsValue::from(v)).collect();
        let _ = self.ctx.set_line_dash(&dash);
    }

    fn draw_bounds(&self, s: &Screening) {
        let ctx = &self.ctx;
        ctx.set_line_width(1.25);
        self.set_dash(&[7.0, 3.0]);
        for (lines, color) in s.curves.iter().zip(self.palette().bounds) {
            ctx.begin_path();
            for line in lines {
                for (i, &p) in line.iter().enumerate() {
                    let [x, y] = self.to_px(p);
                    if i == 0 { ctx.move_to(x, y) } else { ctx.line_to(x, y) }
                }
            }
            ctx.set_stroke_style_str(color);
            ctx.stroke();
        }
        self.set_dash(&[]);
    }

    /// Vùng nhiễu: hình tròn bán kính ρ, đúng tỉ lệ trục, quanh mọi điểm học.
    /// Mỗi lớp tô một lần nên chỗ chồng nhau không đậm lên.
    fn draw_discs(&self, problem: &Problem, rho: f64) {
        let (ctx, pal, plane) = (&self.ctx, self.palette(), &problem.plane);
        let r = rho * self.inner()[0] / (self.view.x1 - self.view.x0);
        ctx.set_line_width(0.75);
        for (class, color) in pal.class.iter().enumerate() {
            ctx.begin_path();
            for &i in plane.train.iter().filter(|&&i| plane.y[i] as usize == class) {
                let [x, y] = self.to_px(plane.p[i]);
                ctx.move_to(x + r, y);
                let _ = ctx.arc(x, y, r, 0.0, TAU);
            }
            ctx.set_fill_style_str(color);
            ctx.set_stroke_style_str(color);
            ctx.set_global_alpha(0.16);
            ctx.fill();
            // Nhiều điểm thì viền nhạt bớt để không thành lưới rối.
            ctx.set_global_alpha(if plane.train.len() > 300 { 0.2 } else { 0.5 });
            ctx.stroke();
        }
        ctx.set_global_alpha(1.0);
    }

    fn draw_query(&self, problem: &Problem, q: Point, class: Option<usize>, near: Option<&Neighbors>) {
        let (ctx, pal) = (&self.ctx, self.palette());
        let [x, y] = self.to_px(q);
        if let Some(n) = near {
            let r = n.radius * self.inner()[0] / (self.view.x1 - self.view.x0);
            ctx.set_stroke_style_str(pal.ink);
            ctx.set_line_width(1.0);
            ctx.begin_path();
            for &i in &n.indices {
                let p = self.to_px(problem.plane.p[i]);
                ctx.move_to(x, y);
                ctx.line_to(p[0], p[1]);
            }
            ctx.set_global_alpha(0.45);
            ctx.stroke();
            ctx.set_global_alpha(1.0);
            ctx.set_line_width(1.0);
            ctx.begin_path();
            match n.metric {
                Metric::Euclidean => {
                    let _ = ctx.arc(x, y, r, 0.0, TAU);
                }
                // Tập điểm cách đều theo Manhattan là hình thoi.
                Metric::Manhattan => {
                    ctx.move_to(x, y - r);
                    ctx.line_to(x + r, y);
                    ctx.line_to(x, y + r);
                    ctx.line_to(x - r, y);
                    ctx.close_path();
                }
            }
            ctx.stroke();
        }
        ctx.begin_path();
        let _ = ctx.arc(x, y, 6.0, 0.0, TAU);
        ctx.set_fill_style_str(class.map_or(pal.dim, |c| pal.class[c]));
        ctx.fill();
        ctx.set_line_width(1.5);
        ctx.set_stroke_style_str(pal.ink);
        ctx.stroke();
        ctx.begin_path();
        for (a, b) in [((-13.0, 0.0), (-9.0, 0.0)), ((9.0, 0.0), (13.0, 0.0)), ((0.0, -13.0), (0.0, -9.0)), ((0.0, 9.0), (0.0, 13.0))] {
            ctx.move_to(x + a.0, y + a.1);
            ctx.line_to(x + b.0, y + b.1);
        }
        ctx.set_line_width(1.5);
        ctx.stroke();
    }

    /// Khi có sàng lọc, hình dạng cho biết tập: F tròn, S tam giác, R vuông rỗng; kiểm tra là dấu ×.
    fn draw_verdicts(&self, problem: &Problem, verdicts: &[Verdict], r: f64) {
        let (ctx, pal, plane) = (&self.points.1, self.palette(), &problem.plane);
        let color = |i: usize| pal.class[plane.y[i] as usize];
        ctx.set_line_width(1.1);
        for class in 0..2 {
            ctx.begin_path();
            for &i in plane.test.iter().filter(|&&i| plane.y[i] == class) {
                let ([x, y], d) = (self.to_px(plane.p[i]), 0.65 * r);
                ctx.move_to(x - d, y - d);
                ctx.line_to(x + d, y + d);
                ctx.move_to(x + d, y - d);
                ctx.line_to(x - d, y + d);
            }
            ctx.set_stroke_style_str(pal.class[class as usize]);
            ctx.stroke();
        }
        // R nằm dưới cùng, F trên cùng.
        for set in [Verdict::Removed, Verdict::Bound, Verdict::Free] {
            for &i in plane.train.iter().filter(|&&i| verdicts[i] == set) {
                let [x, y] = self.to_px(plane.p[i]);
                ctx.begin_path();
                match set {
                    Verdict::Removed => ctx.rect(x - 0.8 * r, y - 0.8 * r, 1.6 * r, 1.6 * r),
                    Verdict::Bound => {
                        let d = 1.4 * r;
                        ctx.move_to(x, y - d);
                        ctx.line_to(x + 0.866 * d, y + 0.5 * d);
                        ctx.line_to(x - 0.866 * d, y + 0.5 * d);
                        ctx.close_path();
                    }
                    Verdict::Free => {
                        let _ = ctx.arc(x, y, r, 0.0, TAU);
                    }
                }
                let hollow = set == Verdict::Removed;
                ctx.set_line_width(if hollow { 1.1 } else { 1.5 });
                ctx.set_stroke_style_str(if hollow { color(i) } else { pal.bg });
                ctx.set_fill_style_str(if hollow { pal.bg } else { color(i) });
                // Viền nền nằm dưới phần tô để tách các điểm chồng nhau.
                if hollow {
                    ctx.set_global_alpha(0.45);
                    ctx.fill();
                    ctx.set_global_alpha(1.0);
                    ctx.stroke();
                } else {
                    ctx.stroke();
                    ctx.fill();
                }
            }
        }
    }

    /// Lớp A là hình tròn, lớp B là hình vuông; tập kiểm tra để rỗng ruột.
    fn draw_points(&self, problem: &Problem) {
        let (ctx, pal, plane) = (&self.points.1, self.palette(), &problem.plane);
        let _ = ctx.set_transform(self.dpr, 0.0, 0.0, self.dpr, 0.0, 0.0);
        ctx.clear_rect(0.0, 0.0, self.size[0], self.size[1]);
        let r = if plane.p.len() > 600 { 2.6 } else { 3.4 } * if self.small { 0.72 } else { 1.0 };
        if let Some(v) = self.verdicts.as_ref().filter(|v| v.len() == plane.p.len()) {
            return self.draw_verdicts(problem, v, r);
        }
        let trace = |i: usize, r: f64| {
            let [x, y] = self.to_px(plane.p[i]);
            ctx.begin_path();
            if plane.y[i] == 0 {
                let _ = ctx.arc(x, y, r, 0.0, TAU);
            } else {
                ctx.rect(x - 0.9 * r, y - 0.9 * r, 1.8 * r, 1.8 * r);
            }
        };
        for (set, hollow) in [(&plane.train, false), (&plane.test, true)] {
            for &i in set {
                let color = pal.class[plane.y[i] as usize];
                trace(i, r + 0.75);
                ctx.set_fill_style_str(pal.bg);
                ctx.fill();
                if hollow {
                    trace(i, r - 0.4);
                    ctx.set_line_width(1.1);
                    ctx.set_stroke_style_str(color);
                    ctx.stroke();
                } else {
                    trace(i, r);
                    ctx.set_fill_style_str(color);
                    ctx.fill();
                }
            }
        }
    }

    fn draw_axes(&self, problem: &Problem) {
        let (ctx, pal, v) = (&self.ctx, self.palette(), &self.view);
        let [w, h] = self.inner();
        ctx.set_font("11.5px K2D, system-ui, sans-serif");
        ctx.set_stroke_style_str(pal.grid);
        ctx.set_fill_style_str(pal.dim);
        ctx.set_line_width(1.0);
        let step = nice_step((v.x1 - v.x0) / (w / 90.0));
        let digits = (-step.log10().floor()).max(0.0) as usize;
        let ticks = |lo: f64, hi: f64| {
            let first = (lo / step).ceil() as i64;
            (first..=(hi / step).floor() as i64).map(move |i| i as f64 * step)
        };
        ctx.begin_path();
        ctx.set_text_align("center");
        ctx.set_text_baseline("top");
        for t in ticks(v.x0, v.x1) {
            let x = self.to_px([t, v.y0])[0].round() + 0.5;
            ctx.move_to(x, TOP);
            ctx.line_to(x, TOP + h);
            let _ = ctx.fill_text(&crate::state::vn(t, digits), x, TOP + h + 6.0);
        }
        ctx.set_text_align("right");
        ctx.set_text_baseline("middle");
        for t in ticks(v.y0, v.y1) {
            let y = self.to_px([v.x0, t])[1].round() + 0.5;
            ctx.move_to(LEFT, y);
            ctx.line_to(LEFT + w, y);
            let _ = ctx.fill_text(&crate::state::vn(t, digits), LEFT - 7.0, y);
        }
        ctx.stroke();
        ctx.set_fill_style_str(pal.ink);
        ctx.set_text_align("center");
        ctx.set_text_baseline("alphabetic");
        let _ = ctx.fill_text_with_max_width(&problem.axes[0], LEFT + w / 2.0, TOP + h + 35.0, w);
        ctx.save();
        let _ = ctx.translate(13.0, TOP + h / 2.0);
        let _ = ctx.rotate(-TAU / 4.0);
        let _ = ctx.fill_text_with_max_width(&problem.axes[1], 0.0, 0.0, h);
        ctx.restore();
    }
}

/// Bước chia trục gần `raw` nhất có dạng 1, 2 hoặc 5 nhân lũy thừa của 10.
pub fn nice_step(raw: f64) -> f64 {
    let base = 10f64.powf(raw.max(1e-12).log10().floor());
    let m = raw / base;
    base * if m <= 1.0 { 1.0 } else if m <= 2.0 { 2.0 } else if m <= 5.0 { 5.0 } else { 10.0 }
}
