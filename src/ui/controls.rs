//! Cột trái: dữ liệu, mặt phẳng 2D và mô hình.

use super::widgets::*;
use crate::{
    catalog::SAMPLES,
    state::*,
};
use leptos::prelude::*;
use ml::{data::{Shape, Table}, models::Kernel};
use std::sync::Arc;
use wasm_bindgen::JsCast;

fn st() -> State {
    expect_context()
}

fn strings<S: ToString>(items: impl IntoIterator<Item = S>) -> Vec<String> {
    items.into_iter().map(|s| s.to_string()).collect()
}

/// Số viết gọn: 0,01 hoặc 1e-9.
fn short(v: f64) -> String {
    if v < 9e-5 { format!("{v:e}") } else { v.to_string().replace('.', ",") }
}

/// Thanh trượt chạy trên một danh sách giá trị có sẵn.
#[component]
fn Choice(
    label: &'static str,
    #[prop(optional)] hint: &'static str,
    items: &'static [f64],
    value: RwSignal<usize>,
) -> impl IntoView {
    view! {
        <Slider label hint value on_change=move |v| value.set(v) max=Signal::stored(items.len() - 1)
            show=move |i: usize| short(items[i]) />
    }
}

#[component]
pub fn Controls() -> impl IntoView {
    view! {
        <DataPanel />
        <ModelPanel />
        <PlanePanel />
    }
}

#[component]
fn DataPanel() -> impl IntoView {
    let s = st();
    let index = Memo::new(move |_| SOURCES.iter().position(|&x| x == s.source.get()).unwrap());
    view! {
        <section class="card">
            <h2>"Dữ liệu"</h2>
            <Segmented
                label="Nguồn dữ liệu"
                options=Signal::stored(strings(["Có sẵn", "Mô phỏng", "Tự vẽ", "Tệp CSV"]))
                value=index
                on_change=move |i: usize| {
                    s.source.set(SOURCES[i]);
                    s.reset_selection();
                }
            />
            <Swap key=index render=move |i| match SOURCES[i] {
                Source::Sample => view! { <SamplePanel /> }.into_any(),
                Source::Synthetic => view! { <SyntheticPanel /> }.into_any(),
                Source::Draw => view! { <DrawPanel /> }.into_any(),
                Source::File => view! { <FilePanel /> }.into_any(),
            } />
        </section>
    }
}

#[component]
fn SamplePanel() -> impl IntoView {
    let s = st();
    // Bộ đang tải; biểu đồ giữ bộ cũ cho tới khi tải xong.
    let pending = RwSignal::new(None::<usize>);
    let error = RwSignal::new(None::<String>);
    let pick = move |i: usize| {
        pending.set(Some(i));
        error.set(None);
        leptos::task::spawn_local(async move {
            let result = SAMPLES[i].load().await;
            // Người dùng đã chọn bộ khác hoặc rời khỏi bảng này trong lúc chờ.
            if pending.try_get_untracked() != Some(Some(i)) {
                return;
            }
            match result {
                Ok(()) => {
                    s.sample.set(i);
                    s.reset_selection();
                }
                Err(e) => error.set(Some(e)),
            }
            pending.set(None);
        });
    };
    view! {
        <Select
            label="Bộ dữ liệu"
            options=Signal::stored(strings(SAMPLES.iter().map(|d| d.name)))
            value=Signal::derive(move || pending.get().unwrap_or(s.sample.get()))
            on_change=pick
        />
        {move || error.get().map(|e| view! { <p class="error" role="alert">{e}</p> })}
        <p class="note">{move || SAMPLES[s.sample.get()].about}</p>
        <Facts />
    }
}

/// Số mẫu, số chiều, số lớp của dữ liệu gốc.
#[component]
fn Facts() -> impl IntoView {
    let s = st();
    move || {
        s.dataset.get().ok().map(|d| {
            let mut extra = Vec::new();
            if d.total > d.len() {
                extra.push(format!("Lấy đều {} trong {} dòng để giữ tốc độ.", d.len(), d.total));
            }
            if d.dropped > 0 {
                extra.push(format!("Bỏ {} dòng thiếu giá trị.", d.dropped));
            }
            view! {
                <dl class="facts">
                    <div><dt>"Mẫu"</dt><dd>{d.len()}</dd></div>
                    <div><dt>"Chiều"</dt><dd>{d.dims()}</dd></div>
                    <div><dt>"Lớp"</dt><dd>{d.classes.len()}</dd></div>
                </dl>
                {extra.into_iter().map(|t| view! { <p class="note">{t}</p> }).collect_view()}
            }
        })
    }
}

#[component]
fn SyntheticPanel() -> impl IntoView {
    let s = st();
    let number = |v: usize| v.to_string();
    view! {
        <Select
            label="Hình dạng"
            options=Signal::stored(strings(Shape::ALL.iter().map(|d| d.name())))
            value=s.shape
            on_change=move |i| s.shape.set(i)
        />
        <Slider label="Số điểm lớp A" value=s.count[0] on_change=move |v| s.count[0].set(v)
            min=10 max=Signal::stored(500usize) step=10 show=number />
        <Slider label="Số điểm lớp B" value=s.count[1] on_change=move |v| s.count[1].set(v)
            min=10 max=Signal::stored(500usize) step=10 show=number />
        <Slider label="Độ nhiễu" value=s.noise on_change=move |v| s.noise.set(v)
            max=Signal::stored(100usize) step=5 show=|v: usize| format!("{v}%") />
        <Slider label="Số chiều" hint="Từ chiều thứ ba trở đi chỉ là nhiễu." value=s.dims
            on_change=move |v| s.dims.set(v) min=2 max=Signal::stored(50usize) show=number />
        <button type="button" class="btn" on:click=move |_| s.seed.update(|v| *v += 1)>"Sinh mẫu khác"</button>
    }
}

#[component]
fn DrawPanel() -> impl IntoView {
    let s = st();
    let count = move |c: u8| s.drawn.with(|d| d.iter().filter(|p| p.1 == c).count());
    view! {
        <p class="note">
            "Bấm hoặc kéo trên biểu đồ để chấm điểm. Mô hình học lại sau mỗi điểm khi đã có đủ hai lớp."
        </p>
        <dl class="facts">
            <div><dt>"Lớp A"</dt><dd>{move || count(0)}</dd></div>
            <div><dt>"Lớp B"</dt><dd>{move || count(1)}</dd></div>
        </dl>
        <div class="buttons">
            <button type="button" class="btn" disabled=move || s.drawn.with(Vec::is_empty)
                on:click=move |_| s.drawn.update(|d| { d.pop(); })>"Bỏ điểm cuối"</button>
            <button type="button" class="btn" disabled=move || s.drawn.with(Vec::is_empty)
                on:click=move |_| s.drawn.set(Vec::new())>"Xóa hết"</button>
        </div>
    }
}

#[component]
fn FilePanel() -> impl IntoView {
    let s = st();
    let pick = move |ev: web_sys::Event| {
        let input: web_sys::HtmlInputElement = ev.target().unwrap().unchecked_into();
        let Some(file) = input.files().and_then(|f| f.get(0)) else { return };
        // Cho phép chọn lại đúng tệp vừa sửa.
        input.set_value("");
        leptos::task::spawn_local(async move {
            let result = if file.size() > 20e6 {
                Err("Tệp lớn hơn 20 MB.".to_string())
            } else {
                match wasm_bindgen_futures::JsFuture::from(file.text()).await {
                    Ok(t) => Table::parse(&t.as_string().unwrap_or_default()),
                    Err(_) => Err("Không đọc được tệp này.".to_string()),
                }
            };
            s.file_name.set(file.name());
            s.label.set(result.as_ref().map_or(0, Table::guess_label));
            s.file.set(Some(Arc::new(result)));
            s.reset_selection();
        });
    };
    let header = Memo::new(move |_| {
        s.file.with(|f| match f.as_deref() {
            Some(Ok(t)) => t.header.clone(),
            _ => Vec::new(),
        })
    });
    view! {
        <label class="btn file">
            <input type="file" accept=".csv,.tsv,.txt,.dat,text/csv" on:change=pick />
            {move || if s.file_name.with(String::is_empty) { "Chọn tệp…".to_string() } else { s.file_name.get() }}
        </label>
        <p class="note">
            "Mỗi dòng là một mẫu, các cột số là đặc trưng. Tệp được đọc ngay trên máy bạn và không gửi đi đâu."
        </p>
        {move || {
            (!header.with(Vec::is_empty))
                .then(|| view! {
                    <Select label="Cột nhãn" options=header value=s.label
                        on_change=move |i| { s.label.set(i); s.reset_selection(); } />
                })
        }}
        {move || {
            s.dataset.get().err().filter(|_| s.file.with(Option::is_some))
                .map(|e| view! { <p class="error" role="alert">{e}</p> })
        }}
        <Facts />
    }
}

#[component]
fn PlanePanel() -> impl IntoView {
    let s = st();
    let classes = Memo::new(move |_| s.dataset.with(|d| d.as_ref().map_or(Vec::new(), |d| d.classes.clone())));
    let many = Memo::new(move |_| classes.with(Vec::len) > 2);
    let b = Signal::derive(move || s.class_b_index());
    let rest = Signal::derive(move || {
        let mut v = vec!["Các lớp còn lại".to_string()];
        v.extend(classes.get());
        v
    });
    let axis_names = Memo::new(move |_| {
        if s.pca.get() {
            s.problem.with(|p| {
                p.as_ref().map_or(Vec::new(), |p| {
                    p.explained
                        .iter()
                        .take(10)
                        .enumerate()
                        .map(|(i, v)| format!("PC{} – {}%", i + 1, vn(100.0 * v, 1)))
                        .collect()
                })
            })
        } else {
            s.dataset.with(|d| d.as_ref().map_or(Vec::new(), |d| d.features.clone()))
        }
    });
    let set_axis = move |k: usize, v: usize| {
        // Chọn trùng trục kia thì hai trục đổi chỗ cho nhau.
        if s.axes[1 - k].get_untracked() == v {
            s.axes[1 - k].set(s.axes[k].get_untracked());
        }
        s.axes[k].set(v);
    };
    let kept = move || {
        let (x, y) = (s.axes[0].get(), s.axes[1].get());
        s.problem.with(|p| {
            let p = p.as_ref().ok()?;
            let sum = p.explained.get(x)? + p.explained.get(y)?;
            Some(format!("Hai trục này giữ {}% phương sai của dữ liệu gốc.", vn(100.0 * sum, 1)))
        })
    };
    let drawing = move || s.source.get() == Source::Draw;
    view! {
        <section class="card" hidden=drawing>
            <h2>"Bài toán"</h2>
            {move || {
                many.get()
                    .then(|| view! {
                        <Select label="Lớp A" options=rest
                            value=Signal::derive(move || s.class_a.get().map_or(0, |a| a + 1))
                            on_change=move |i: usize| {
                                let a = i.checked_sub(1);
                                // Chọn trùng lớp B thì nhường lớp B cho lớp kế tiếp.
                                if a == Some(s.class_b_index()) {
                                    s.class_b.set((i) % classes.with_untracked(Vec::len));
                                }
                                s.class_a.set(a);
                            } />
                        <Select label="Lớp B (lớp dương)" options=classes value=b
                            on_change=move |i: usize| {
                                if s.class_a.get_untracked() == Some(i) {
                                    s.class_a.set(None);
                                }
                                s.class_b.set(i);
                            } />
                    })
            }}
            <Slider label="Giữ lại để kiểm tra" value=s.test_pct on_change=move |v| s.test_pct.set(v)
                max=Signal::stored(50usize) step=5
                show=|v: usize| if v == 0 { "Không".into() } else { format!("{v}%") } />
            <button type="button" class="btn" disabled=move || s.test_pct.get() == 0
                on:click=move |_| s.split_seed.update(|v| *v += 1)>"Chia lại ngẫu nhiên"</button>
            {move || {
                s.needs_projection()
                    .then(|| view! {
                        <h3>"Đưa về mặt phẳng 2D"</h3>
                        <Segmented
                            label="Cách đưa về 2D"
                            options=Signal::stored(strings(["PCA", "Hai đặc trưng"]))
                            value=Signal::derive(move || !s.pca.get() as usize)
                            on_change=move |i: usize| {
                                s.axes[0].set(0);
                                s.axes[1].set(1);
                                s.pca.set(i == 0);
                            }
                        />
                        <div class="pair">
                            <Select label="Trục ngang" options=axis_names value=s.axes[0] on_change=move |v| set_axis(0, v) />
                            <Select label="Trục dọc" options=axis_names value=s.axes[1] on_change=move |v| set_axis(1, v) />
                        </div>
                        {move || {
                            s.pca.get()
                                .then(|| view! {
                                    <p class="note">{kept}</p>
                                    <Switch label="Chuẩn hóa trước PCA"
                                        hint="Để đặc trưng có số lớn không lấn át." value=s.scale />
                                })
                        }}
                    })
            }}
        </section>
    }
}

#[component]
fn ModelPanel() -> impl IntoView {
    let s = st();
    view! {
        <section class="card">
            <h2>"Mô hình"</h2>
            <Select label="Thuật toán" options=Signal::stored(strings(MODELS))
                value=s.model on_change=move |i| s.model.set(i) />
            <Swap key=s.model render=move |m| view! { <Params model=m /> } />
        </section>
    }
}

#[component]
fn Params(model: usize) -> impl IntoView {
    let s = st();
    let number = |v: usize| v.to_string();
    let k_max = Signal::derive(move || {
        let n = s.problem.with(|p| p.as_ref().map_or(99, |p| p.plane.train.len())).clamp(1, 99);
        if n % 2 == 0 { n - 1 } else { n }
    });
    let limit = move || {
        view! {
            <Slider label="Số epoch tối đa" value=s.epochs on_change=move |v| s.epochs.set(v)
                max=Signal::stored(EPOCHS.len() - 1) show=move |i: usize| EPOCHS[i].to_string() />
        }
    };
    let iterative = move || {
        view! {
            <Choice label="Tốc độ học" items=&RATES value=s.rate />
            {limit()}
        }
    };
    let robust = move || {
        view! {
            <Choice label="Hệ số phạt C" hint="Càng lớn thì càng ít chấp nhận điểm vượt lề." items=&PENALTIES value=s.penalty />
            <Slider label="Mức nhiễu t" hint="Bán kính vùng nhiễu ρ = t · ρ_crit, rộng dần theo t. Từ 100% thì nghiệm là w = 0."
                value=s.radius on_change=move |v| s.radius.set(v)
                max=Signal::stored(90usize) step=10 show=move |v: usize| format!("{v}% (ρ = {})", vn(s.snapshot.with(|n| n.rho), 3)) />
        }
    };
    match model {
        SVM => view! {
            <p class="note">"Tìm biên cách xa hai lớp nhất. Kernel cho phép biên cong."</p>
            <Segmented label="Kernel" options=Signal::stored(strings(["Thẳng", "RBF", "Đa thức", "Sigmoid"]))
                value=s.kernel on_change=move |i| s.kernel.set(i) />
            {move || match s.spec_of(SVM) {
                ml::models::Spec::Svm { kernel: Kernel::Rbf { .. }, .. } => Some(view! {
                    <Choice label="Gamma γ" hint="Càng lớn thì biên càng uốn sát từng điểm." items=&GAMMAS value=s.gamma />
                }.into_any()),
                ml::models::Spec::Svm { kernel: Kernel::Poly { .. }, .. } => Some(view! {
                    <Slider label="Bậc đa thức" value=s.degree on_change=move |v| s.degree.set(v)
                        min=2 max=Signal::stored(4usize) show=number />
                }.into_any()),
                _ => None,
            }}
            <Choice label="Điều chuẩn λ" hint="Càng lớn thì biên càng rộng và đơn giản." items=&LAMBDAS value=s.lambda />
            {iterative()}
        }.into_any(),
        ROBUST => view! {
            <p class="note">
                "Mỗi điểm được phép lệch tối đa ρ theo mọi hướng, và biên phải đúng cả với trường hợp lệch xấu nhất. Biên luôn đi qua gốc tọa độ."
            </p>
            {robust()}
            <Choice label="Dừng khi khoảng cách đối ngẫu dưới" items=&GAP_TOLS value=s.gap_tol />
        }.into_any(),
        SCREENED => view! {
            <p class="note">
                "Cùng bài toán và cùng nghiệm với Robust SVM, nhưng giữa chừng loại bớt điểm đã chắc chắn kết quả để phải tính ít hơn. Ngoài đường LB = 1 là loại được (R), trong đường UB = 1 là chắc chắn α = C (S)."
            </p>
            {robust()}
            <Slider label="Số vòng sàng lọc tối đa" value=s.rounds on_change=move |v| s.rounds.set(v)
                min=1 max=Signal::stored(10usize) show=number />
            <Choice label="Sai số vòng đầu" hint="Mỗi vòng sau giải kỹ hơn 5 lần." items=&FIRST_TOLS value=s.first_tol />
            <Choice label="Sai số nhỏ nhất của vòng" items=&LAST_TOLS value=s.last_tol />
            <Choice label="Dừng khi khoảng cách đối ngẫu dưới" items=&GAP_TOLS value=s.gap_tol />
        }.into_any(),
        LOGISTIC => view! {
            <p class="note">"Ước lượng xác suất thuộc lớp B bằng hàm sigmoid của một tổ hợp tuyến tính."</p>
            <Choice label="Điều chuẩn λ" hint="Càng lớn thì trọng số càng nhỏ." items=&LAMBDAS value=s.lambda />
            {iterative()}
        }.into_any(),
        PERCEPTRON => view! {
            <p class="note">
                "Chỉ sửa trọng số khi đoán sai, dừng khi không còn lỗi. Nếu hai lớp không tách được bằng đường thẳng thì biên dao động mãi."
            </p>
            {iterative()}
        }.into_any(),
        KNN => view! {
            <p class="note">"Lấy lớp chiếm đa số trong K điểm học gần nhất. K lẻ để không hòa phiếu."</p>
            <Slider label="Số láng giềng K" value=s.k on_change=move |v: usize| s.k.set(v | 1)
                min=1 max=k_max step=2 show=number />
            <Segmented label="Khoảng cách" options=Signal::stored(strings(["Euclid", "Manhattan"]))
                value=s.metric on_change=move |i| s.metric.set(i) />
        }.into_any(),
        TREE => view! {
            <p class="note">"Chia mặt phẳng bằng các câu hỏi dạng “x lớn hơn t?”, chọn câu làm giảm độ lẫn Gini nhiều nhất."</p>
            <Slider label="Độ sâu tối đa" value=s.depth on_change=move |v| s.depth.set(v)
                min=1 max=Signal::stored(15usize) show=number />
            <Slider label="Số mẫu tối thiểu để chia" value=s.min_split on_change=move |v| s.min_split.set(v)
                max=Signal::stored(MIN_SPLITS.len() - 1) show=move |i: usize| MIN_SPLITS[i].to_string() />
        }.into_any(),
        BAYES => view! {
            <p class="note">"Coi mỗi trục là một phân phối chuẩn độc lập trong từng lớp rồi áp dụng định lý Bayes."</p>
            <Choice label="Làm mượt phương sai" hint="Tính theo tỉ lệ của phương sai lớn nhất." items=&SMOOTHINGS value=s.smoothing />
        }.into_any(),
        _ => view! {
            <p class="note">"Giả định hai lớp có chung ma trận hiệp phương sai nên biên luôn là đường thẳng."</p>
            <Slider label="Hệ số co" hint="0% dùng nguyên hiệp phương sai, 100% coi hai trục độc lập và đều nhau."
                value=s.shrinkage on_change=move |v| s.shrinkage.set(v)
                max=Signal::stored(100usize) step=5 show=|v: usize| format!("{v}%") />
        }.into_any(),
    }
}
