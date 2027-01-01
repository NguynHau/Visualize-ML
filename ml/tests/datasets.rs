//! Mọi tệp dữ liệu có sẵn phải đọc được và đủ điều kiện để học.

use ml::data::Table;

#[test]
fn bundled_datasets_are_valid() {
    let dir = concat!(env!("CARGO_MANIFEST_DIR"), "/../assets/data");
    let mut count = 0;
    for entry in std::fs::read_dir(dir).unwrap() {
        let path = entry.unwrap().path();
        let table = Table::parse(&std::fs::read_to_string(&path).unwrap()).unwrap();
        let d = table.dataset(table.header.len() - 1).unwrap();
        assert!(!table.header[0].starts_with("Cột"), "{path:?} thiếu tiêu đề");
        // Không cột nào bị coi là cột chữ rồi bỏ đi.
        assert_eq!(d.dims(), table.header.len() - 1, "{path:?}");
        assert!(d.len() >= 100 && d.classes.len() >= 2, "{path:?}");
        count += 1;
    }
    assert_eq!(count, 26);
}
