# Visualize-ML

Trang web cho xem chín thuật toán phân loại nhị phân học và vẽ biên quyết định theo từng epoch. Toàn bộ phần tính toán, vẽ và giao diện viết bằng Rust, biên dịch sang WebAssembly và chạy trong trình duyệt, không cần máy chủ.

## Có gì

- **Dữ liệu:** 26 bộ có sẵn (xem [Nguồn](#nguồn)), mười một kiểu mô phỏng, tự chấm điểm bằng chuột, hoặc mở tệp CSV. Tệp CSV chỉ được đọc trên máy người dùng.
- **Mô hình:** SVM (kernel thẳng, RBF, đa thức, sigmoid), Robust SVM, Robust SVM + Safe screening, Logistic Regression, Perceptron, KNN, cây quyết định, Gaussian Naive Bayes, LDA.
- **Đánh giá:** chia tập học và tập kiểm tra theo từng lớp; độ chính xác, Precision, Recall, F1, AUC, ma trận nhầm lẫn, đường ROC, đường học theo epoch, độ chính xác theo K hoặc theo độ sâu cây, và bảng so sánh cả chín mô hình.
- **Biểu đồ:** mất mát hoặc hàm mục tiêu, độ chính xác, phân bố điểm số của hai lớp, ROC; Robust SVM có thêm độ chính xác, F1 và AUC theo mức nhiễu t, đặt cạnh SVM; bản có Safe screening có thêm thời gian giải, tỉ lệ sàng lọc và lượt tính mẫu theo C, đường hội tụ và số mẫu còn phải tính.
- **Đối chiếu:** Robust SVM so với SVM (cùng C, ρ = 0) về Accuracy, F1, AUC, nghiệm và bề rộng lề; Robust SVM + Safe screening so với SVM và Robust SVM, thêm số lượt tính mẫu, thời gian và tỉ lệ sàng lọc.
- **Thử nhiễu ngẫu nhiên:** cộng nhiễu Gauss vào tập kiểm tra với độ mạnh tùy chọn, tách khỏi t, rồi so Accuracy, F1, AUC của SVM với Robust SVM qua nhiều lượt thử.
- **Đưa về 2D:** chọn hai thành phần chính bất kỳ của PCA, hoặc hai đặc trưng gốc.

## Robust SVM và Safe screening

Hai mục này giải cùng một bài toán nên phải cho cùng một nghiệm. Safe screening chỉ bớt việc: mẫu chắc chắn có α = 0 (tập R) bị bỏ, mẫu chắc chắn có α = C (tập S) gộp thành một số hạng cố định, và chỉ tập F còn phải tối ưu.

Cả hai dừng khi khoảng cách đối ngẫu P(w) − D(α) trên **toàn bộ** tập học không quá 10⁻⁸. Vì P lồi mạnh, mỗi nghiệm khi đó cách nghiệm đúng không quá √(2·10⁻⁸) ≈ 1,4·10⁻⁴. Kiểm thử `both_robust_solvers_agree_on_every_dataset` chạy 26 bộ dữ liệu × 16 cấu hình (C, ρ): hai nghiệm lệch nhau tối đa 2,1·10⁻⁵, và safe screening dùng ít hơn 57% lượt tính mẫu. Sàng lọc có thể cần nhiều epoch hơn, nhưng mỗi epoch rẻ hơn.

Trên đồ thị, mỗi điểm học có một vùng nhiễu hình tròn bán kính ρ = t·ρ_crit, vẽ đúng tỉ lệ trục và rộng dần theo t.

## Chạy trên máy

Cần [Rust](https://rustup.rs) và [Trunk](https://trunkrs.dev).

```sh
rustup target add wasm32-unknown-unknown
cargo install trunk --locked
trunk serve --release
```

Rồi mở <http://127.0.0.1:8080>. Kiểm thử phần thuật toán bằng `cargo test -p ml --release`.

## Đưa lên GitHub Pages

1. Đẩy kho lên GitHub, nhánh `main`.
2. Vào **Settings → Pages**, mục **Source** chọn **GitHub Actions**.
3. Mỗi lần đẩy lên `main`, [pages.yml](.github/workflows/pages.yml) chạy kiểm thử, build và xuất bản.

Đường dẫn trong trang là tương đối nên kho tên gì cũng chạy được.

## Cấu trúc

| Đường dẫn | Nội dung |
|---|---|
| `ml/` | Dữ liệu, PCA, chín thuật toán, chỉ số, đường đồng mức. Rust thuần, không dùng thư viện ngoài |
| `src/state.rs` | Trạng thái giao diện và các bước từ dữ liệu gốc tới bài toán 2D |
| `src/engine.rs` | Vòng lặp khung hình: học, tính lưới điểm số, vẽ |
| `src/plot.rs` | Biểu đồ chính trên canvas |
| `src/ui/` | Giao diện (Leptos) |
| `assets/` | Dữ liệu mẫu, font K2D, biểu tượng |

Trình duyệt vẫn cần một tệp HTML, một tệp CSS và đoạn JavaScript nạp WebAssembly. Đoạn JavaScript đó do `wasm-bindgen` sinh ra khi build, không viết tay.

## Lưu ý khi đọc kết quả

- Mô hình học trên **hai chiều** đang hiển thị, không phải trên toàn bộ đặc trưng, nên độ chính xác thường thấp hơn khi dùng đủ chiều.
- PCA và phép chuẩn hóa chỉ ước lượng từ tập học để tập kiểm tra không bị lộ.
- Bộ nhiều lớp được đưa về nhị phân bằng cách chọn một lớp so với một lớp khác hoặc so với tất cả lớp còn lại.
- Tốc độ học của SVM và Logistic được chia cho độ lớn trung bình của dữ liệu (không dưới 1), và điều chuẩn L2 dùng bước ẩn. Nhờ vậy mọi giá trị trên thanh trượt đều ổn định.
- SVM học bằng hạ dưới gradient nên "điểm trong biên" chỉ xấp xỉ tập support vector.
- Robust SVM giải bài toán đối ngẫu bằng FISTA, không có hệ số tự do b nên biên luôn đi qua gốc tọa độ. Dữ liệu không nằm quanh gốc thì kết quả sẽ kém.
- Safe screening cho cùng nghiệm với Robust SVM trong sai số dừng, khác ở chỗ bỏ bớt mẫu khi đang giải. Hình trên biểu đồ: F chấm tròn, S tam giác, R ô vuông rỗng.
- Kernel sigmoid không xác định dương nên không bảo đảm hội tụ về nghiệm tối ưu.

## Nguồn

- Font [K2D](https://github.com/cadsondemak/K2D) của Cadson Demak, giấy phép SIL Open Font License 1.1 (`assets/fonts/OFL.txt`).

25 bộ lấy từ UCI Machine Learning Repository theo giấy phép [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Pima Indians Diabetes không còn trên UCI nên lấy từ jbrownlee/Datasets.

| Bộ dữ liệu | Tệp trong `assets/data` |
|---|---|
| [Iris](https://archive.ics.uci.edu/dataset/53) | `iris.csv` |
| [Balance Scale](https://archive.ics.uci.edu/dataset/12) | `balance-scale.csv` |
| [Banknote Authentication](https://archive.ics.uci.edu/dataset/267) | `banknote.csv` |
| [Blood Transfusion Service Center](https://archive.ics.uci.edu/dataset/176) | `blood-transfusion.csv` |
| [Breast Cancer Coimbra](https://archive.ics.uci.edu/dataset/451) | `breast-cancer-coimbra.csv` |
| [Breast Cancer Wisconsin (Diagnostic)](https://archive.ics.uci.edu/dataset/17) | `breast-cancer-diagnostic.csv` |
| [Breast Cancer Wisconsin (Original)](https://archive.ics.uci.edu/dataset/15) | `breast-cancer-original.csv` |
| [Connectionist Bench (Sonar, Mines vs. Rocks)](https://archive.ics.uci.edu/dataset/151) | `sonar.csv` |
| [Diabetic Retinopathy Debrecen](https://archive.ics.uci.edu/dataset/329) | `diabetic-retinopathy.csv` |
| [Ecoli](https://archive.ics.uci.edu/dataset/39) | `ecoli.csv` |
| [Glass Identification](https://archive.ics.uci.edu/dataset/42) | `glass.csv` |
| [Haberman's Survival](https://archive.ics.uci.edu/dataset/43) | `haberman.csv` |
| [Heart Failure Clinical Records](https://archive.ics.uci.edu/dataset/519) | `heart-failure.csv` |
| [Ionosphere](https://archive.ics.uci.edu/dataset/52) | `ionosphere.csv` |
| [Mammographic Mass](https://archive.ics.uci.edu/dataset/161) | `mammographic-mass.csv` |
| [Parkinsons](https://archive.ics.uci.edu/dataset/174) | `parkinsons.csv` |
| [Pima Indians Diabetes](https://github.com/jbrownlee/Datasets) | `pima.csv` |
| [SPECTF Heart](https://archive.ics.uci.edu/dataset/96) | `spectf.csv` |
| [Statlog (Australian Credit Approval)](https://archive.ics.uci.edu/dataset/143) | `australian-credit.csv` |
| [Statlog (Heart)](https://archive.ics.uci.edu/dataset/145) | `heart.csv` |
| [Statlog (Image Segmentation)](https://archive.ics.uci.edu/dataset/147) | `image-segmentation.csv` |
| [Statlog (Vehicle Silhouettes)](https://archive.ics.uci.edu/dataset/149) | `vehicle.csv` |
| [Vertebral Column](https://archive.ics.uci.edu/dataset/212) | `vertebral-column.csv` |
| [Wine](https://archive.ics.uci.edu/dataset/109) | `wine.csv` |
| [Wine Quality](https://archive.ics.uci.edu/dataset/186) | `wine-quality.csv` |
| [Yeast](https://archive.ics.uci.edu/dataset/110) | `yeast.csv` |

Thay đổi so với bản gốc, không sửa số đo nào:

- Tên bộ, cột và lớp giữ nguyên tiếng Anh. Mã lớp dạng số được thay bằng ý nghĩa ghi trong tài liệu nguồn; nguồn không ghi rõ thì viết `tên cột = mã`.
- Cột nhãn chuyển về cuối, bỏ cột mã số hồ sơ và cột chữ, ô thiếu để trống.
- Tên cột bị trùng ở Parkinsons và Diabetic Retinopathy Debrecen sửa theo tài liệu. Một dòng bị lệch cột ở Statlog (Vehicle Silhouettes) khôi phục từ tệp `.dat` gốc.
- Bộ nhiều hơn 2000 dòng được lấy đều 2000 dòng khi hiển thị.

Tác giả: Tan-Hau Nguyen
