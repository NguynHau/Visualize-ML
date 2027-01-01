//! 26 bộ dữ liệu có sẵn. Tên bộ, tên cột và tên lớp giữ nguyên theo nguồn, không dịch.
//!
//! Iris nằm sẵn trong tệp WebAssembly; các bộ khác được tải từ thư mục `data` khi chọn tới.

use ml::data::{Dataset, Table};
use std::{cell::RefCell, collections::HashMap, sync::Arc};
use wasm_bindgen::JsCast;
use wasm_bindgen_futures::JsFuture;

pub struct Sample {
    pub name: &'static str,
    /// Tên tệp trong `assets/data`, không kèm đuôi.
    file: &'static str,
    /// Lớp B mặc định.
    target: &'static str,
    pub about: &'static str,
}

const fn sample(name: &'static str, file: &'static str, target: &'static str, about: &'static str) -> Sample {
    Sample { name, file, target, about }
}

pub static SAMPLES: [Sample; 26] = [
    sample(
        "Iris",
        "iris",
        "Iris-virginica",
        "Số đo đài hoa và cánh hoa của ba loài diên vĩ, R. A. Fisher công bố năm 1936.",
    ),
    sample(
        "Balance Scale",
        "balance-scale",
        "right",
        "Cân nghiêng bên nào, tính từ khối lượng và khoảng cách của hai quả cân.",
    ),
    sample(
        "Banknote Authentication",
        "banknote",
        "class = 1",
        "Đặc trưng wavelet từ ảnh chụp tiền giấy. Nguồn không ghi rõ lớp nào là tiền thật.",
    ),
    sample(
        "Blood Transfusion Service Center",
        "blood-transfusion",
        "donating blood",
        "Lịch sử hiến máu ở Tân Trúc, Đài Loan, dùng để đoán ai hiến máu vào tháng 3/2007.",
    ),
    sample(
        "Breast Cancer Coimbra",
        "breast-cancer-coimbra",
        "Patients",
        "Chỉ số máu và thể trạng của 64 người bệnh ung thư vú và 52 người khỏe mạnh.",
    ),
    sample(
        "Breast Cancer Wisconsin (Diagnostic)",
        "breast-cancer-diagnostic",
        "malignant",
        "Ba mươi số đo nhân tế bào từ ảnh chọc hút khối u vú. Số 1, 2, 3 ở cuối tên cột là trung bình, sai số chuẩn và giá trị xấu nhất.",
    ),
    sample(
        "Breast Cancer Wisconsin (Original)",
        "breast-cancer-original",
        "malignant",
        "Chín đặc điểm tế bào của khối u vú, mỗi đặc điểm chấm từ 1 đến 10.",
    ),
    sample(
        "Connectionist Bench (Sonar, Mines vs. Rocks)",
        "sonar",
        "Mine",
        "Tín hiệu sonar dội lại từ ống kim loại hoặc từ đá. Nhiều chiều so với số mẫu.",
    ),
    sample(
        "Diabetic Retinopathy Debrecen",
        "diabetic-retinopathy",
        "contains signs of DR",
        "Đặc trưng từ ảnh đáy mắt Messidor, dùng để tìm dấu hiệu bệnh võng mạc do tiểu đường.",
    ),
    sample(
        "Ecoli",
        "ecoli",
        "cp",
        "Vị trí của protein trong vi khuẩn E. coli. Tám lớp rất lệch nhau, có lớp chỉ hai mẫu.",
    ),
    sample(
        "Glass Identification",
        "glass",
        "headlamps",
        "Chiết suất và thành phần oxit của sáu loại kính, phục vụ giám định hình sự.",
    ),
    sample(
        "Haberman's Survival",
        "haberman",
        "died within 5 years",
        "Khả năng sống sau phẫu thuật ung thư vú. Hai lớp chồng lấn nhiều nên khó tách.",
    ),
    sample(
        "Heart Failure Clinical Records",
        "heart-failure",
        "death_event = 1",
        "Hồ sơ của 299 người suy tim. death_event = 1 là đã mất trong thời gian theo dõi.",
    ),
    sample(
        "Ionosphere",
        "ionosphere",
        "good",
        "Tín hiệu radar dội về từ tầng điện ly, chia thành tốt và xấu.",
    ),
    sample(
        "Mammographic Mass",
        "mammographic-mass",
        "malignant",
        "Khối u trên ảnh chụp nhũ, mô tả bằng đánh giá BI-RADS và tuổi.",
    ),
    sample(
        "Parkinsons",
        "parkinsons",
        "Parkinson's",
        "Số đo giọng nói của người bệnh Parkinson và người khỏe mạnh.",
    ),
    sample(
        "Pima Indians Diabetes",
        "pima",
        "tested positive for diabetes",
        "Chỉ số y tế của phụ nữ người Pima từ 21 tuổi. Một số ô ghi 0 ở glucose, huyết áp, insulin hay BMI thực ra là thiếu số liệu.",
    ),
    sample(
        "SPECTF Heart",
        "spectf",
        "diagnosis = 1",
        "Số đếm trên 22 vùng tim lúc nghỉ (R) và lúc gắng sức (S) từ ảnh SPECT. Nguồn không ghi rõ mã nào là bất thường.",
    ),
    sample(
        "Statlog (Australian Credit Approval)",
        "australian-credit",
        "+",
        "Đơn xin thẻ tín dụng. Tên cột và giá trị đã được nguồn ẩn đi để giữ bí mật.",
    ),
    sample(
        "Statlog (Heart)",
        "heart",
        "presence",
        "Mười ba chỉ số khám tim, dùng để đoán có bệnh tim hay không.",
    ),
    sample(
        "Statlog (Image Segmentation)",
        "image-segmentation",
        "path",
        "Đặc trưng màu và cạnh của các vùng nhỏ trong ảnh ngoài trời, bảy lớp bề mặt.",
    ),
    sample(
        "Statlog (Vehicle Silhouettes)",
        "vehicle",
        "van",
        "Đặc trưng hình học từ bóng của bốn loại xe.",
    ),
    sample(
        "Vertebral Column",
        "vertebral-column",
        "Spondylolisthesis",
        "Sáu số đo xương chậu và cột sống thắt lưng của người bình thường và hai nhóm bệnh.",
    ),
    sample(
        "Wine",
        "wine",
        "class = 3",
        "Phân tích hóa học của rượu vang làm từ ba giống nho.",
    ),
    sample(
        "Wine Quality",
        "wine-quality",
        "quality = 7",
        "Chỉ số hóa lý của vang đỏ và vang trắng vinho verde, kèm điểm chất lượng từ 0 đến 10.",
    ),
    sample(
        "Yeast",
        "yeast",
        "NUC",
        "Vị trí của protein trong tế bào nấm men, mười lớp lệch nhau.",
    ),
];

thread_local! {
    static LOADED: RefCell<HashMap<&'static str, Arc<Dataset>>> = RefCell::default();
}

fn parse(csv: &str) -> Result<Dataset, String> {
    let table = Table::parse(csv)?;
    let mut ds = table.dataset(table.header.len() - 1)?;
    // Xếp lớp theo tên thay vì theo thứ tự gặp trong tệp.
    let mut sorted = ds.classes.clone();
    sorted.sort();
    for y in &mut ds.y {
        *y = sorted.iter().position(|c| *c == ds.classes[*y]).unwrap();
    }
    ds.classes = sorted;
    Ok(ds)
}

async fn download(file: &str) -> Option<String> {
    let response = JsFuture::from(web_sys::window()?.fetch_with_str(&format!("data/{file}.csv"))).await.ok()?;
    let response: web_sys::Response = response.dyn_into().ok()?;
    if !response.ok() {
        return None;
    }
    JsFuture::from(response.text().ok()?).await.ok()?.as_string()
}

impl Sample {
    /// Dữ liệu đã tải, nếu có.
    pub fn get(&self) -> Option<Arc<Dataset>> {
        LOADED.with_borrow(|l| l.get(self.file).cloned())
    }

    pub async fn load(&self) -> Result<(), String> {
        if self.get().is_some() {
            return Ok(());
        }
        let csv = download(self.file).await.ok_or(format!("Không tải được {}. Kiểm tra mạng rồi chọn lại.", self.name))?;
        self.store(&csv)
    }

    fn store(&self, csv: &str) -> Result<(), String> {
        let ds = Arc::new(parse(csv)?);
        LOADED.with_borrow_mut(|l| l.insert(self.file, ds));
        Ok(())
    }

    pub fn target(&self) -> usize {
        self.get().and_then(|d| d.classes.iter().position(|c| c == self.target)).unwrap_or(1)
    }
}

/// Nạp bộ đầu tiên để trang có dữ liệu ngay khi mở.
pub fn init() {
    let _ = SAMPLES[0].store(include_str!("../assets/data/iris.csv"));
}
