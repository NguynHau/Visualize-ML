//! Phần toán của Visualize-ML: dữ liệu, chiếu về 2D, chín thuật toán và các chỉ số.
//!
//! Quy ước dùng xuyên suốt: nhãn 0 là lớp A, nhãn 1 là lớp B, và điểm số
//! `score > 0` nghĩa là mô hình dự đoán lớp B.

pub mod data;
pub mod field;
pub mod metrics;
pub mod models;
pub mod project;
pub mod rng;
pub mod stress;

pub type Point = [f64; 2];
