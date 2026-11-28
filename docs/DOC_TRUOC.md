# Đồ án tổng hợp CO3101 – Topic 11: Brain Decoding from MEG – Nhóm 1

Thành viên: Trương Hữu Quốc Gia Bình (2310314), Nguyễn Hữu Cầu (2352129).

## Nội dung gói

| Thư mục / tệp | Nội dung |
| --- | --- |
| `CON_THIEU.md` | **Danh sách việc còn thiếu và cách làm tiếp** |
| `code/` | Mã nguồn đầy đủ, 21 kiểm thử, README hướng dẫn chạy, notebook Colab |
| `results/tong_hop.csv` | Bảng tổng hợp kết quả các thí nghiệm đã chạy |
| `results/ket_qua_chi_tiet.json` | Kết quả chi tiết: cấu hình, lịch sử từng epoch, F1 từng lớp, ma trận nhầm lẫn, thống kê dữ liệu |
| `figures/` | 7 biểu đồ dùng trong báo cáo |

Báo cáo cuối kỳ (bản trực tuyến, tải được dạng Word/PDF): https://claude.ai/artifact/WxLE86x2mxPHEe9vDDELnY

## Kết quả chính (tập test, Sherlock1 phiên 12)

- **Speech Detection:** tốt nhất A2 (không PCA), F1-macro 0,743. Mốc đoán lớp phổ biến: 0,428.
- **Phoneme Classification (từng cửa sổ 0,5 s):** A1 đạt F1-macro 0,040. Mốc ngẫu nhiên theo tỉ lệ lớp: 0,026. Các cấu hình phoneme còn lại chưa chạy xong (xem `CON_THIEU.md`).
