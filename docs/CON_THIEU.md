# Những gì còn thiếu – Đồ án Brain Decoding from MEG (Nhóm 1)

*Cập nhật: 19/11/2026. Hạn nộp báo cáo cuối kỳ: cuối giai đoạn L.O.3 (tuần 11–13, đến 30/11/2026); tuần 14 (07/12) là tuần dự trữ.*

## 1. Thí nghiệm chưa chạy xong (ưu tiên cao nhất)

| Việc | Trạng thái | Ghi chú |
| --- | --- | --- |
| Speech A0–A5 | Xong | Có số liệu, chưa có tệp dự đoán và checkpoint (mất khi Colab bị thu hồi) |
| Phoneme A0, A1 | Xong | Như trên |
| Phoneme A3 (instance norm) | **Thiếu** | Đã chạy 2 lần nhưng Colab ngắt phiên giữa chừng |
| Phoneme A4 (+ trọng số lớp) | **Thiếu** | |
| Phoneme G100 (trung bình 100 cửa sổ) | **Thiếu** | Quan trọng nhất: đây là cách các bài báo đo, cần để so sánh với tài liệu |
| Phoneme A2 (không PCA) | **Thiếu** | |
| Phoneme A5 (+ tăng cường) | **Thiếu** | |
| Khoảng tin cậy bootstrap 95% | **Thiếu** | Báo cáo mục 5.2 đã cam kết; cần `test_predictions.npz` → phải chạy lại cả speech và phoneme A1 |
| Checkpoint `best.pt` của mô hình | **Thiếu** | Kế hoạch môn học (L.O.2) yêu cầu nộp checkpoint/weights |

**Lý do:** Colab miễn phí thu hồi máy ảo khi đóng trình duyệt hoặc không thao tác khoảng 1 giờ, và ngày 19/11 đã hết hạn mức GPU. Cần GPU T4 khoảng 2 giờ liên tục.

**Cách chạy bù** (ai trong nhóm còn hạn mức GPU Colab/Kaggle đều chạy được):

1. Mở `code/DATH_MEG_BrainDecoding.ipynb` trên Colab, chọn T4 GPU, tải 5 tệp `.py` lên `/content/DATH_MEG/code`.
2. Chạy các ô theo thứ tự (khoảng 7 phút tải dữ liệu, 15 phút speech, khoảng 1,5 giờ phoneme).
3. **Giữ tab Colab mở và thao tác vài phút một lần** (hoặc chạy ô theo dõi), nếu không phiên sẽ bị ngắt.
4. Chạy ô cuối để nén và tải `DATH_MEG_results.zip` về máy **ngay khi xong**.

## 2. Báo cáo cuối kỳ

Báo cáo đang ở dạng tài liệu trực tuyến (đã có đủ mục 1–8, tóm tắt, tài liệu tham khảo, phụ lục, 5 biểu đồ). Có thể tải về dạng Word hoặc PDF từ trang tài liệu.

Cần cập nhật sau khi có kết quả phoneme:

- [ ] Mục 6.2: điền bảng phoneme A3, A4, A2, A5 và G100 (F1-macro trung bình ± độ lệch chuẩn qua 10 lần gom nhóm).
- [ ] Mục 6.1, 6.2: thêm khoảng tin cậy bootstrap; kiểm tra lại các nhận xét về chênh lệch nhỏ (< 0,02 F1) giữa các cấu hình speech.
- [ ] Mục 7.2: phân tích lỗi phoneme theo kết quả tốt nhất và G100 (F1 từng âm vị, ma trận nhầm lẫn).
- [ ] Mục 8 và Tóm tắt: viết lại kết luận phoneme; bỏ các dòng "đang chạy bổ sung".
- [ ] Phụ lục: thêm biểu đồ ma trận nhầm lẫn và đường loss train.
- [ ] Rà soát định dạng theo mẫu của khoa (bìa, danh sách thành viên, mục lục) nếu thầy yêu cầu.

## 3. Thuyết trình

- [ ] Slide trình bày cuối kỳ (khoảng 12 slide: bài toán, tài liệu, dữ liệu, phương pháp, thiết kế thí nghiệm, kết quả speech, kết quả phoneme, phân tích lỗi, kết luận).
- [ ] Video trình bày đưa lên YouTube và dán link vào tệp `.txt` trong thư mục nhóm (theo mail 24/09 của thầy Toàn).

## 4. Nộp bài

- [ ] Nộp vào thư mục "Report-261 → Nhóm 1" trên Drive: báo cáo cuối kỳ, mã nguồn, checkpoint, slide, link video.
- [ ] Bổ sung phần L.O.2 còn trống (tuần 8–10: mã nguồn, checkpoint, báo cáo tiến độ) — thư mục nhóm chưa có.
- [ ] Hỏi thầy Toàn hạn nộp chính xác và hình thức báo cáo cuối kỳ (trình bày trực tiếp hay video).

## 5. Phân công gợi ý

| Việc | Người |
| --- | --- |
| Chạy bù thí nghiệm phoneme + tải checkpoint | (điền tên) |
| Cập nhật báo cáo mục 6–8 | (điền tên) |
| Slide + video | (điền tên) |
| Nộp bài lên Drive | (điền tên) |
