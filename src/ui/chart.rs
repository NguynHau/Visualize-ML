//! Biểu đồ bằng SVG, có đường dò và ô giá trị khi rê chuột.

use crate::{plot::nice_step, state::{vn, Line}};
use leptos::{html, prelude::*};

#[derive(Clone, PartialEq)]
pub enum Kind {
    Line,
    /// Cột liền nhau, rộng bằng khoảng cách giữa hai điểm.
    Bars,
    /// Miền xếp chồng lên các mức cho trước.
    Stack(Vec<f64>),
}

/// Một chuỗi số liệu; `style` là lớp CSS quyết định màu và kiểu nét.
#[derive(Clone, PartialEq)]
pub struct Series {
    pub name: &'static str,
    pub style: &'static str,
    pub kind: Kind,
    pub line: Line,
}

impl Series {
    pub fn line(name: &'static str, style: &'static str, line: Line) -> Self {
        Series { name, style, kind: Kind::Line, line }
    }
    /// Tập học rồi tập kiểm tra.
    pub fn sets([a, b]: [Line; 2]) -> Vec<Self> {
        vec![Self::line("Học", "train", a), Self::line("Kiểm tra", "test", b)]
    }
}

#[derive(Clone, Copy, PartialEq, Default)]
pub enum Unit {
    #[default]
    Plain,
    Count,
    Percent,
    /// Giá trị là log₁₀ của số cần hiện.
    Log,
}

#[derive(Clone, PartialEq, Default)]
pub struct Chart {
    pub title: String,
    pub x_label: &'static str,
    pub x_digits: usize,
    /// Tên của các hoành độ 0, 1, 2…; rỗng thì trục hoành là số.
    pub x_names: Vec<String>,
    /// Chuỗi rỗng thì bỏ qua.
    pub series: Vec<Series>,
    pub x: [f64; 2],
    pub y: [f64; 2],
    pub unit: Unit,
    /// Vạch đứng tại các hoành độ đáng chú ý.
    pub marks: Vec<f64>,
    /// Vạch ngang, ví dụ ngưỡng dừng.
    pub level: Option<f64>,
    /// Đường chéo của mô hình đoán ngẫu nhiên.
    pub diagonal: bool,
}

/// 10ᵏ viết bằng số mũ nhỏ.
fn power(k: f64) -> String {
    let digits = ["⁰", "¹", "²", "³", "⁴", "⁵", "⁶", "⁷", "⁸", "⁹"];
    let n = k.round() as i64;
    let sign = if n < 0 { "⁻" } else { "" };
    let text: String = n.abs().to_string().bytes().map(|b| digits[(b - b'0') as usize]).collect();
    format!("10{sign}{text}")
}

/// Số rất nhỏ hoặc rất lớn viết dạng 3,1·10⁻⁷.
pub fn scientific(v: f64) -> String {
    if v == 0.0 || !v.is_finite() {
        return "0".into();
    }
    let k = v.abs().log10().floor();
    format!("{}·{}", vn(v / 10f64.powf(k), 1), power(k))
}

impl Chart {
    fn x_text(&self, x: f64, digits: usize) -> String {
        self.x_names.get(x.round() as usize).cloned().unwrap_or_else(|| vn(x, digits))
    }
    fn sx(&self, x: f64) -> f64 {
        100.0 * (x - self.x[0]) / (self.x[1] - self.x[0]).max(1e-9)
    }
    fn sy(&self, y: f64) -> f64 {
        100.0 * (1.0 - (y - self.y[0]) / (self.y[1] - self.y[0]).max(1e-9))
    }
    /// Đường nét và miền tô của một chuỗi.
    fn paths(&self, k: usize) -> [String; 2] {
        let Some(s) = self.series.get(k) else { return Default::default() };
        let join = |pts: &mut dyn Iterator<Item = [f64; 2]>| {
            let mut d = String::new();
            for (i, p) in pts.enumerate() {
                d += &format!("{}{:.2} {:.2}", if i == 0 { "M" } else { "L" }, self.sx(p[0]), self.sy(p[1]));
            }
            d
        };
        match &s.kind {
            Kind::Line => [join(&mut s.line.iter().copied().filter(|p| p[1].is_finite())), String::new()],
            Kind::Bars => {
                let half = s.line.get(1).map_or(0.5, |p| (p[0] - s.line[0][0]) / 2.0);
                let top = join(&mut s.line.iter().flat_map(|p| [[p[0] - half, p[1]], [p[0] + half, p[1]]]));
                let fill = if top.is_empty() { String::new() } else { format!("{top}V100H0Z") };
                [top, fill]
            }
            Kind::Stack(floor) => {
                let lift = |(p, f): (&[f64; 2], &f64)| [p[0], p[1] + f];
                let top = join(&mut s.line.iter().zip(floor).map(lift));
                let up = s.line.iter().zip(floor).map(lift);
                let down = s.line.iter().zip(floor).rev().map(|(p, f)| [p[0], *f]);
                let fill = join(&mut up.chain(down));
                [top, if fill.is_empty() { fill } else { fill + "Z" }]
            }
        }
    }
    fn value(&self, v: f64) -> String {
        match self.unit {
            Unit::Plain => vn(v, 3),
            Unit::Count => vn(v, 0),
            Unit::Percent => format!("{}%", vn(100.0 * v, 1)),
            Unit::Log => match 10f64.powf(v) {
                x if (0.01..10.0).contains(&x) => vn(x, 2),
                x if (10.0..1e7).contains(&x) => vn(x, if x < 100.0 { 1 } else { 0 }),
                x => scientific(x),
            },
        }
    }
    fn ticks(range: [f64; 2], count: f64, whole: bool) -> (Vec<f64>, f64) {
        let step = nice_step((range[1] - range[0]) / count);
        let step = if whole { step.max(1.0) } else { step };
        let first = (range[0] / step - 1e-6).ceil() as i64;
        let last = (range[1] / step + 1e-6).floor() as i64;
        ((first..=last).map(|i| i as f64 * step).collect(), step)
    }
    fn y_ticks(&self) -> (Vec<f64>, f64) {
        Self::ticks(self.y, if self.unit == Unit::Log { 7.0 } else { 4.0 }, matches!(self.unit, Unit::Log | Unit::Count))
    }
}

/// Khoảng trục tung từ 0 tới giá trị lớn nhất.
pub fn zero_range(lines: &[Line]) -> [f64; 2] {
    let top = lines.iter().flatten().map(|p| p[1]).filter(|v| v.is_finite()).fold(0.0, f64::max).max(0.02);
    let step = nice_step(top / 4.0);
    [0.0, (top / step).ceil() * step]
}

/// Khoảng trục tung cho độ chính xác, cắt gần giá trị nhỏ nhất.
pub fn accuracy_range(lines: &[Line; 2]) -> [f64; 2] {
    let low = lines.iter().flatten().map(|p| p[1]).filter(|v| v.is_finite()).fold(1.0, f64::min);
    [((low * 10.0 - 0.2).floor() / 10.0).clamp(0.0, 0.9), 1.0]
}

/// Khoảng trục tung ôm sát số liệu, rộng ít nhất 0,1 để chênh lệch nhỏ không bị phóng đại quá mức.
pub fn close_range(lines: &[Line]) -> [f64; 2] {
    let values = || lines.iter().flatten().map(|p| p[1]).filter(|v| v.is_finite());
    let low = ((values().fold(1.0, f64::min) * 20.0 - 0.2).floor() / 20.0).clamp(0.0, 0.9);
    let high = ((values().fold(0.0, f64::max) * 20.0 + 0.2).ceil() / 20.0).min(1.0);
    [low, high.max(low + 0.1)]
}

fn nearest(line: &Line, x: f64) -> Option<[f64; 2]> {
    line.iter().min_by(|a, b| (a[0] - x).abs().total_cmp(&(b[0] - x).abs())).copied()
}

#[component]
pub fn LineChart(#[prop(into)] chart: Signal<Chart>) -> impl IntoView {
    let area = NodeRef::<html::Div>::new();
    let hover = RwSignal::new(None::<f64>);
    // Hoành độ có dữ liệu gần con trỏ nhất.
    let picked = Memo::new(move |_| {
        let f = hover.get()?;
        chart.with(|c| {
            let x = c.x[0] + f * (c.x[1] - c.x[0]);
            c.series.iter().filter_map(|s| nearest(&s.line, x)).map(|p| p[0]).min_by(|a, b| {
                (a - x).abs().total_cmp(&(b - x).abs())
            })
        })
    });
    let moved = move |ev: web_sys::PointerEvent| {
        if let Some(el) = area.get_untracked() {
            let r = el.get_bounding_client_rect();
            hover.set(Some(((ev.client_x() as f64 - r.left()) / r.width().max(1.0)).clamp(0.0, 1.0)));
        }
    };
    // Giữ nguyên các phần tử path, chỉ đổi tọa độ, nên vẽ lại rất nhẹ.
    let count = Memo::new(move |_| chart.with(|c| c.series.len()));
    let style = move |k: usize| chart.with(|c| c.series.get(k).map_or("", |s| s.style));
    view! {
        <figure class="chart">
            <h3>{move || chart.with(|c| c.title.clone())}</h3>
            <div class="y-ticks" aria-hidden="true">
                {move || {
                    chart.with(|c| {
                        let (ticks, step) = c.y_ticks();
                        let scale = if c.unit == Unit::Percent { 100.0 } else { 1.0 };
                        let digits = (-(step * scale).log10().floor()).max(0.0) as usize;
                        ticks
                            .into_iter()
                            .map(|t| {
                                let text = match c.unit {
                                    Unit::Log => power(t),
                                    Unit::Percent => vn(t * scale, digits) + "%",
                                    _ => vn(t, digits),
                                };
                                view! { <span style:top=format!("{}%", c.sy(t))>{text}</span> }
                            })
                            .collect_view()
                    })
                }}
            </div>
            <div class="area" node_ref=area on:pointermove=moved on:pointerdown=moved on:pointerleave=move |_| hover.set(None)>
                <svg viewBox="0 0 100 100" preserveAspectRatio="none" aria-hidden="true">
                    {move || {
                        chart.with(|c| {
                            c.y_ticks()
                                .0
                                .into_iter()
                                .map(|t| view! { <line class="grid" x1="0" x2="100" y1=c.sy(t) y2=c.sy(t) /> })
                                .collect_view()
                        })
                    }}
                    {move || {
                        (0..count.get())
                            .map(|k| {
                                view! {
                                    <path class=move || format!("fill {}", style(k)) d=move || chart.with(|c| c.paths(k)[1].clone()) />
                                }
                            })
                            .collect_view()
                    }}
                    {move || {
                        chart.with(|c| {
                            c.diagonal.then(|| view! { <line class="chance" x1="0" y1="100" x2="100" y2="0" /> })
                        })
                    }}
                    {move || {
                        chart.with(|c| {
                            c.marks
                                .iter()
                                .map(|&m| view! { <line class="mark" x1=c.sx(m) x2=c.sx(m) y1="0" y2="100" /> })
                                .collect_view()
                        })
                    }}
                    {move || {
                        chart.with(|c| {
                            c.level.map(|v| view! { <line class="mark" x1="0" x2="100" y1=c.sy(v) y2=c.sy(v) /> })
                        })
                    }}
                    {move || {
                        picked
                            .get()
                            .map(|x| {
                                let x = chart.with(|c| c.sx(x));
                                view! { <line class="probe" x1=x x2=x y1="0" y2="100" /> }
                            })
                    }}
                    {move || {
                        (0..count.get())
                            .map(|k| view! { <path class=move || style(k) d=move || chart.with(|c| c.paths(k)[0].clone()) /> })
                            .collect_view()
                    }}
                </svg>
                {move || {
                    picked
                        .get()
                        .map(|x| {
                            let left = chart.with(|c| c.sx(x));
                            view! {
                                <div class="tip" class:flip={left > 50.0} style:left=format!("{left}%")>
                                    <b>{chart.with(|c| format!("{} {}", c.x_label, c.x_text(x, c.x_digits)))}</b>
                                    {chart.with(|c| {
                                        c.series
                                            .iter()
                                            .filter_map(|s| {
                                                // Đường đã dừng trước vị trí này thì không có giá trị để hiện.
                                                let near = 0.02 * (c.x[1] - c.x[0]);
                                                let p = nearest(&s.line, x)
                                                    .filter(|p| p[1].is_finite() && (p[0] - x).abs() <= near)?;
                                                Some(view! {
                                                    <span><i class=format!("key {}", s.style)></i>{s.name}<b>{c.value(p[1])}</b></span>
                                                })
                                            })
                                            .collect_view()
                                    })}
                                </div>
                            }
                        })
                }}
            </div>
            <div class="x-ticks" aria-hidden="true">
                {move || {
                    chart.with(|c| {
                        let (ticks, step) = Chart::ticks(c.x, if c.x_names.is_empty() { 5.0 } else { 10.0 }, !c.x_names.is_empty());
                        let digits = (-step.log10().floor()).max(0.0) as usize;
                        ticks
                            .into_iter()
                            .map(|t| view! { <span style:left=format!("{}%", c.sx(t))>{c.x_text(t, digits)}</span> })
                            .collect_view()
                    })
                }}
            </div>
            <figcaption>
                <span>{move || chart.with(|c| c.x_label)}</span>
                <span class="keys">
                    {move || {
                        chart.with(|c| {
                            c.series
                                .iter()
                                .filter(|s| !s.line.is_empty())
                                .map(|s| view! { <span><i class=format!("key {}", s.style)></i>{s.name}</span> })
                                .collect_view()
                        })
                    }}
                </span>
            </figcaption>
        </figure>
    }
}
