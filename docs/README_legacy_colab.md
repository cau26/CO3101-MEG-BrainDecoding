# Brain Decoding from MEG — Nhóm 1 (CO3101, HK261)

Mã nguồn đồ án tổng hợp hướng Trí tuệ nhân tạo: **Speech Detection** và **Phoneme Classification** từ tín hiệu MEG trên bộ dữ liệu **LibriBrain 2025**.

Thành viên: Trương Hữu Quốc Gia Bình (2310314), Nguyễn Hữu Cầu (2352129).
Giảng viên hướng dẫn: Trần Tuấn Anh, Mai Xuân Toàn, Trần Hồng Tài.

## Tệp

| Tệp | Nội dung |
| --- | --- |
| `meg_pipeline.py` | Toàn bộ pipeline: tải dữ liệu, chuẩn hóa, kho dữ liệu trên GPU, PCA, CNN 1D, huấn luyện, đánh giá, tổng hợp kết quả, dữ liệu giả lập để chạy thử |
| `test_pipeline.py` | 18 kiểm thử đơn vị (pytest) |
| `make_figures.py` | Gom kết quả thành `bundle.json` và vẽ biểu đồ cho báo cáo |
| `analysis_bootstrap.py` | Khoảng tin cậy bootstrap 95% của F1-macro trên test và so sánh ghép cặp giữa các cấu hình |
| `test_analysis.py` | 3 kiểm thử cho `analysis_bootstrap.py` |
| `DATH_MEG_BrainDecoding.ipynb` | Notebook chạy trên Google Colab (GPU T4) |

## Cài đặt

```bash
pip install pnpl==0.2.0 torch numpy pandas h5py scikit-learn matplotlib pytest
```

## Chạy

```bash
# 1. Chạy thử toàn bộ luồng với dữ liệu giả lập (CPU, ~2 phút)
python meg_pipeline.py selftest --max-epochs 4

# 2. Kiểm thử đơn vị
python -m pytest -q test_pipeline.py test_analysis.py

# 3. Tải dữ liệu thật (30 bản ghi train + validation + test, ~17 GB)
python meg_pipeline.py download --data data/LibriBrain --train-runs 30

# 4. Chạy tất cả thí nghiệm (A0–A5 cho speech, A0–A5 + G100 cho phoneme)
python meg_pipeline.py run-all --data data/LibriBrain --out results --train-runs 30

# 5. Bảng tổng hợp và biểu đồ
python meg_pipeline.py summary --out results
python analysis_bootstrap.py --results results --n-boot 1000
python make_figures.py bundle --results results --out bundle.json
python make_figures.py figures --bundle bundle.json --out figures
```

Lệnh `run-all` bỏ qua thí nghiệm đã có `test.json`, nên có thể chạy lại sau khi phiên Colab bị ngắt.

## Cấu hình thí nghiệm

| Mã | Chuẩn hóa | PCA | Trọng số lớp | Tăng cường | Mẫu |
| --- | --- | --- | --- | --- | --- |
| A0 | — | — | — | — | luôn đoán lớp phổ biến nhất |
| A1 | global | 64 | không | không | từng cửa sổ |
| A2 | global | không (306) | không | không | từng cửa sổ |
| A3 | instance | 64 | không | không | từng cửa sổ |
| A4 | instance | 64 | 1/√n | không | từng cửa sổ |
| A5 | instance | 64 | 1/√n | có | từng cửa sổ |
| G100 | instance | 64 | không | không | trung bình 100 cửa sổ cùng âm vị (phoneme) |

## Kết quả lưu ra

`results/inventory.json` (thống kê dữ liệu), `results/summary.csv`, và cho mỗi `results/<task>/<exp>/`: `info.json`, `history.json`, `best.pt`, `val_best.json`, `test.json` (F1 từng lớp, ma trận nhầm lẫn), `test_predictions.npz`.
