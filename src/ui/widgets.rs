//! Các điều khiển dùng chung.

use leptos::{html, prelude::*};
use std::time::Duration;
use wasm_bindgen::{closure::Closure, JsCast};

/// Nhóm chọn một. Nền của mục đang chọn là một khối trượt giữa các ô bằng nhau.
#[component]
pub fn Segmented(
    #[prop(into)] label: String,
    #[prop(into)] options: Signal<Vec<String>>,
    #[prop(into)] value: Signal<usize>,
    #[prop(into)] on_change: Callback<usize>,
    /// Xếp dọc thay vì ngang.
    #[prop(optional)]
    vertical: bool,
) -> impl IntoView {
    let root = NodeRef::<html::Div>::new();
    let key = move |ev: web_sys::KeyboardEvent| {
        let n = options.with_untracked(Vec::len);
        let i = value.get_untracked();
        let next = match ev.key().as_str() {
            "ArrowRight" | "ArrowDown" => (i + 1) % n,
            "ArrowLeft" | "ArrowUp" => (i + n - 1) % n,
            "Home" => 0,
            "End" => n - 1,
            _ => return,
        };
        ev.prevent_default();
        on_change.run(next);
        // Phần tử con đầu tiên là khối trượt.
        if let Some(b) = root.get_untracked().and_then(|r| r.children().item(next as u32 + 1)) {
            let _ = b.unchecked_into::<web_sys::HtmlElement>().focus();
        }
    };
    view! {
        <div
            node_ref=root
            class=if vertical { "seg vertical" } else { "seg" }
            role="radiogroup"
            aria-label=label
            style=move || format!("--n:{};--i:{}", options.with(Vec::len).max(1), value.get())
            on:keydown=key
        >
            <span class="pill" aria-hidden="true"></span>
            {move || {
                options
                    .get()
                    .into_iter()
                    .enumerate()
                    .map(|(i, text)| {
                        let on = move || value.get() == i;
                        view! {
                            <button
                                type="button"
                                role="radio"
                                class:on=on
                                aria-checked=move || on().to_string()
                                tabindex=move || if on() { "0" } else { "-1" }
                                on:click=move |_| on_change.run(i)
                            >
                                {text}
                            </button>
                        }
                    })
                    .collect_view()
            }}
        </div>
    }
}

/// Thanh trượt số nguyên từ `min` đến `max`; `show` đổi giá trị thành chữ.
#[component]
pub fn Slider(
    #[prop(into)] label: String,
    #[prop(into, optional)] hint: String,
    #[prop(into)] value: Signal<usize>,
    #[prop(into)] on_change: Callback<usize>,
    #[prop(default = 0)] min: usize,
    #[prop(into)] max: Signal<usize>,
    #[prop(default = 1)] step: usize,
    #[prop(into)] show: Callback<usize, String>,
) -> impl IntoView {
    let shown = move || value.get().min(max.get());
    let text = move || show.run(shown());
    view! {
        <label class="field">
            <span class="row">
                <span>{label}</span>
                <output>{text}</output>
            </span>
            <input
                type="range"
                min=min
                max=move || max.get()
                step=step
                prop:value=move || shown().to_string()
                aria-valuetext=text
                style=move || {
                    let span = max.get().saturating_sub(min).max(1) as f64;
                    format!("--p:{}", shown().saturating_sub(min) as f64 / span)
                }
                on:input=move |ev| {
                    if let Ok(v) = event_target_value(&ev).parse() {
                        on_change.run(v)
                    }
                }
            />
            {(!hint.is_empty()).then(|| view! { <small>{hint}</small> })}
        </label>
    }
}

#[component]
pub fn Select(
    #[prop(into)] label: String,
    #[prop(into)] options: Signal<Vec<String>>,
    #[prop(into)] value: Signal<usize>,
    #[prop(into)] on_change: Callback<usize>,
) -> impl IntoView {
    view! {
        <label class="field">
            <span>{label}</span>
            <select on:change=move |ev| {
                if let Ok(v) = event_target_value(&ev).parse() {
                    on_change.run(v)
                }
            }>
                {move || {
                    options
                        .get()
                        .into_iter()
                        .enumerate()
                        .map(|(i, text)| {
                            view! { <option value=i selected=move || value.get() == i>{text}</option> }
                        })
                        .collect_view()
                }}
            </select>
        </label>
    }
}

#[component]
pub fn Switch(#[prop(into)] label: String, #[prop(into)] hint: String, value: RwSignal<bool>) -> impl IntoView {
    view! {
        <button
            type="button"
            class="switch"
            role="switch"
            aria-checked=move || value.get().to_string()
            on:click=move |_| value.update(|v| *v = !*v)
        >
            <span>{label}<small>{hint}</small></span>
            <i aria-hidden="true"></i>
        </button>
    }
}

/// Gọi `f` mỗi khi kích thước phần tử đổi, suốt thời gian phần tử còn trên trang.
pub fn observe_size(el: &web_sys::Element, f: impl FnMut() + 'static) {
    let cb = Closure::<dyn FnMut()>::new(f);
    if let Ok(o) = web_sys::ResizeObserver::new(cb.as_ref().unchecked_ref()) {
        o.observe(el);
        let hold = StoredValue::new_local((o, cb));
        on_cleanup(move || {
            hold.with_value(|(o, _)| o.disconnect());
        });
    }
}

/// Thay nội dung theo `key`: cũ mờ đi 80 ms, mới trượt vào theo hướng vừa chuyển, chiều cao đổi dần.
#[component]
pub fn Swap(#[prop(into)] key: Signal<usize>, #[prop(into)] render: Render) -> impl IntoView {
    let shown = RwSignal::new(key.get_untracked());
    let leaving = RwSignal::new(false);
    let motion = RwSignal::new("");
    let height = RwSignal::new(None::<i32>);
    let inner = NodeRef::<html::Div>::new();
    Effect::new(move |_| {
        let k = key.get();
        if k == shown.get_untracked() {
            leaving.set(false);
            return;
        }
        leaving.set(true);
        set_timeout(
            move || {
                // Bấm liên tục: chỉ hiện mục được chọn sau cùng.
                let (Some(k), Some(old)) = (key.try_get_untracked(), shown.try_get_untracked()) else { return };
                leaving.set(false);
                if k != old {
                    motion.set(if k > old { "swap-in next" } else { "swap-in prev" });
                    shown.set(k);
                }
            },
            Duration::from_millis(80),
        );
    });
    Effect::new(move |_| {
        if let Some(el) = inner.get() {
            let node: web_sys::HtmlElement = el.clone().unchecked_into();
            observe_size(&el, move || height.set(Some(node.offset_height())));
        }
    });
    view! {
        <div class="swap" style:height=move || height.get().map(|h| format!("{h}px"))>
            <div node_ref=inner class:leaving=leaving>
                {move || view! { <div class=motion.get_untracked()>{(render.0)(shown.get())}</div> }}
            </div>
        </div>
    }
}

/// Hàm dựng nội dung theo khóa.
pub struct Render(Box<dyn Fn(usize) -> AnyView + Send>);

impl<F, V> From<F> for Render
where
    F: Fn(usize) -> V + Send + 'static,
    V: IntoAny,
{
    fn from(f: F) -> Self {
        Render(Box::new(move |k| f(k).into_any()))
    }
}
