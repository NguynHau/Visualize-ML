mod chart;
mod controls;
mod duel;
mod noise;
mod results;
mod shake;
mod sweep;
mod widgets;

use crate::{engine, state::*};
use controls::Controls;
use leptos::{html, prelude::*};
use results::{Analysis, Results};
use wasm_bindgen::{closure::Closure, JsCast};
use widgets::{observe_size, Segmented};

fn storage() -> Option<web_sys::Storage> {
    web_sys::window()?.local_storage().ok()?
}

/// Nền sáng, tối hoặc theo hệ thống; ghi lên thẻ html để CSS và canvas dùng chung.
fn setup_theme(s: State) {
    let saved = storage().and_then(|l| l.get_item("theme").ok()?).and_then(|v| v.parse().ok());
    s.theme.set(saved.filter(|v| *v < 3usize).unwrap_or(0));
    let media = window().match_media("(prefers-color-scheme: dark)").ok().flatten();
    let system = RwSignal::new(media.as_ref().is_some_and(|m| m.matches()));
    if let Some(m) = media {
        let m2 = m.clone();
        let cb = Closure::<dyn FnMut()>::new(move || system.set(m2.matches()));
        let _ = m.add_event_listener_with_callback("change", cb.as_ref().unchecked_ref());
        cb.forget();
    }
    Effect::new(move |_| {
        let choice = s.theme.get();
        let dark = if choice == 0 { system.get() } else { choice == 2 };
        if let Some(root) = document().document_element() {
            let _ = root.set_attribute("data-theme", if dark { "dark" } else { "light" });
        }
        if let Some(l) = storage() {
            let _ = l.set_item("theme", &choice.to_string());
        }
        s.dark.set(dark);
        engine::with(|e| e.set_dark(dark));
    });
}

#[component]
pub fn App() -> impl IntoView {
    let s = State::new();
    provide_context(s);
    engine::init(s);
    setup_theme(s);
    Effect::new(move |_| {
        let (problem, spec) = (s.problem.get(), s.spec_of(s.model.get()));
        engine::with(|e| e.configure(problem, spec));
    });
    Effect::new(move |before: Option<usize>| {
        let now = s.epochs.get();
        if before.is_some_and(|b| b != now) {
            engine::with(|e| e.limit_changed());
        }
        now
    });
    view! {
        <header>
            <svg viewBox="0 0 32 32" aria-hidden="true">
                <rect width="32" height="32" rx="9" class="tile" />
                <path d="M5 23C12 23 12 9 27 9" />
                <circle cx="10" cy="11" r="3" />
                <rect x="19" y="18" width="6" height="6" rx="1.4" />
            </svg>
            <h1>"Visualize-ML"</h1>
            <p>"Xem thuật toán phân loại học từng bước"</p>
            <Segmented label="Nền" options=Signal::stored(["Tự động", "Sáng", "Tối"].map(String::from).to_vec())
                value=s.theme on_change=move |i| s.theme.set(i) />
        </header>
        <main>
            <div class="left"><Controls /></div>
            <div class="center">
                <Stage />
                <Analysis />
            </div>
            <div class="right"><Results /></div>
        </main>
    }
}

/// Biểu đồ chính, chú thích và thanh điều khiển việc học.
#[component]
fn Stage() -> impl IntoView {
    let s: State = expect_context();
    let canvas = NodeRef::<html::Canvas>::new();
    let held = StoredValue::new(false);
    let last = StoredValue::new(None::<[f64; 2]>);
    Effect::new(move |_| {
        let Some(c) = canvas.get() else { return };
        observe_size(&c, || {
            engine::with(|e| e.resize());
        });
        engine::with(|e| e.attach(c));
        // Nhãn trên canvas cần vẽ lại sau khi font tải xong.
        leptos::task::spawn_local(async {
            if let Ok(ready) = document().fonts().ready() {
                let _ = wasm_bindgen_futures::JsFuture::from(ready).await;
            }
            engine::with(|e| e.redraw());
        });
    });
    let touch = move |ev: &web_sys::PointerEvent, first: bool| {
        let Some(p) = engine::with(|e| e.locate(ev.offset_x() as f64, ev.offset_y() as f64)).flatten() else { return };
        if s.ask_mode() {
            engine::with(|e| e.ask(p));
            return;
        }
        let far = |q: [f64; 2], r: f64| (q[0] - p[0]).hypot(q[1] - p[1]) > r;
        match s.brush.get_untracked() {
            Brush::Erase => {
                if s.drawn.with_untracked(|d| d.iter().any(|q| !far(q.0, 0.3))) {
                    s.drawn.update(|d| d.retain(|q| far(q.0, 0.3)));
                }
            }
            brush => {
                // Khi kéo, hai điểm liên tiếp cách nhau một khoảng để không dồn cục.
                let apart = first || last.get_value().is_none_or(|q| far(q, 0.35));
                if apart && s.drawn.with_untracked(Vec::len) < ml::data::MAX_ROWS {
                    last.set_value(Some(p));
                    s.drawn.update(|d| d.push((p, (brush == Brush::B) as u8)));
                }
            }
        }
    };
    let down = move |ev: web_sys::PointerEvent| {
        if ev.button() != 0 {
            return;
        }
        held.set_value(true);
        if let Some(c) = canvas.get_untracked() {
            let _ = c.set_pointer_capture(ev.pointer_id());
        }
        touch(&ev, true);
    };
    let key = move |ev: web_sys::KeyboardEvent| {
        let (dx, dy) = match ev.key().as_str() {
            "ArrowLeft" => (-1.0, 0.0),
            "ArrowRight" => (1.0, 0.0),
            "ArrowUp" => (0.0, 1.0),
            "ArrowDown" => (0.0, -1.0),
            _ => return,
        };
        ev.prevent_default();
        engine::with(|e| e.nudge(dx, dy));
    };
    let save = move |_| {
        let Some(url) = engine::with(|e| e.png()).flatten() else { return };
        if let Ok(a) = document().create_element("a") {
            let a: web_sys::HtmlAnchorElement = a.unchecked_into();
            a.set_href(&url);
            a.set_download("visualize-ml.png");
            a.click();
        }
    };
    let drawing = Memo::new(move |_| s.source.get() == Source::Draw);
    let names = Memo::new(move |_| s.problem.with(|p| p.as_ref().ok().map(|p| {
        let n = |c| p.plane.y.iter().filter(|&&y| y == c).count();
        (p.names.clone(), [n(0), n(1)], p.plane.test.len())
    })));
    let iterative = Memo::new(move |_| s.snapshot.with(|n| n.ready && n.iterative));
    let rho = Memo::new(move |_| s.snapshot.with(|n| n.rho));
    let message = move || {
        if let Err(e) = s.problem.get() {
            return Some(e);
        }
        if s.snapshot.with(|n| n.ready) {
            return None;
        }
        Some(if drawing.get() {
            "Chấm ít nhất một điểm cho mỗi lớp để mô hình bắt đầu học.".to_string()
        } else {
            "Tập học cần có cả hai lớp.".to_string()
        })
    };
    let status = move || {
        s.snapshot.with(|n| {
            let model = s.model.get();
            let max = s.limit_of(model);
            if n.converged && n.iterative {
                format!("Hội tụ ở epoch {}", n.epoch)
            } else if max == ROBUST_LIMIT {
                format!("Epoch {}", n.epoch)
            } else {
                format!("Epoch {} / {max}", n.epoch)
            }
        })
    };
    view! {
        <section class="card stage">
            <div class="legend">
                {move || {
                    names.get().map(|(n, count, test)| {
                        // Khi sàng lọc, hình dạng dùng để chỉ tập R, S, F nên lớp chỉ phân biệt bằng màu.
                        let screened = s.model.get() == SCREENED;
                        let [a, b] = n;
                        view! {
                            <span><i class="dot a"></i>{a}<small>{count[0]}</small></span>
                            <span><i class="dot b" class:round=screened></i>{b}<small>{count[1]}</small></span>
                            {(test > 0).then(|| view! { <span><i class=if screened { "cross" } else { "dot hollow" }></i>"Kiểm tra"<small>{test}</small></span> })}
                        }
                    })
                }}
                <span><i class="rule"></i>"Biên quyết định"</span>
                {move || (s.model.get() <= SCREENED).then(|| view! { <span><i class="rule dashed"></i>"Lề f(x) = ±1"</span> })}
                {move || match s.model.get() {
                    SVM => Some(view! { <span><i class="dot halo"></i>"Điểm trong biên"</span> }.into_any()),
                    SCREENED => Some(view! {
                        <span><i class="rule lb"></i>"LB = 1"</span>
                        <span><i class="rule ub"></i>"UB = 1"</span>
                        <span><i class="dot removed"></i>"R: loại"</span>
                        <span><i class="triangle"></i>"S: α = C"</span>
                        <span><i class="dot free"></i>"F: chưa rõ"</span>
                    }.into_any()),
                    _ => None,
                }}
                {move || (rho.get() > 0.0).then(|| view! {
                    <span><i class="disc"></i>{format!("Vùng nhiễu, bán kính ρ = {}", vn(rho.get(), 3))}</span>
                })}
                <button type="button" class="btn quiet" on:click=save>"Lưu ảnh"</button>
            </div>
            <div class="canvas">
                <canvas
                    node_ref=canvas
                    class:draw=drawing
                    tabindex="0"
                    role="application"
                    aria-label="Mặt phẳng dữ liệu. Dùng phím mũi tên để dời điểm truy vấn."
                    on:pointerdown=down
                    on:pointermove=move |ev| if held.get_value() { touch(&ev, false) }
                    on:pointerup=move |_| held.set_value(false)
                    on:pointercancel=move |_| held.set_value(false)
                    on:keydown=key
                ></canvas>
                {move || message().map(|m| view! { <p class="empty" role="status">{m}</p> })}
            </div>
            {move || {
                drawing.get().then(|| view! {
                    <Segmented
                        label="Bút vẽ"
                        options=Signal::stored(["Lớp A", "Lớp B", "Tẩy", "Truy vấn"].map(String::from).to_vec())
                        value=Signal::derive(move || BRUSHES.iter().position(|&b| b == s.brush.get()).unwrap())
                        on_change=move |i: usize| s.brush.set(BRUSHES[i])
                    />
                })
            }}
            {move || {
                iterative.get().then(|| view! {
                    <div class="transport">
                        <button type="button" class="btn primary" on:click=move |_| { engine::with(|e| e.toggle_play()); }>
                            {move || {
                                if s.playing.get() {
                                    "Tạm dừng"
                                } else if s.snapshot.with(|n| n.finished) {
                                    "Học lại"
                                } else {
                                    "Tiếp tục"
                                }
                            }}
                        </button>
                        <button type="button" class="btn" disabled=move || s.snapshot.with(|n| n.finished)
                            on:click=move |_| { engine::with(|e| e.step_once()); }>"Một epoch"</button>
                        <button type="button" class="btn"
                            on:click=move |_| { engine::with(|e| e.restart(false)); }>"Về đầu"</button>
                        <output>{status}</output>
                        <Segmented
                            label="Tốc độ"
                            options=Signal::stored(["Chậm", "Vừa", "Nhanh", "Tối đa"].map(String::from).to_vec())
                            value=s.speed
                            on_change=move |i| s.speed.set(i)
                        />
                    </div>
                })
            }}
        </section>
    }
}
