# Brain Decoding from MEG — Nhóm 1 (CO3101, HK261)

Đồ án tổng hợp hướng Trí tuệ nhân tạo: **Speech Detection** và **Phoneme Classification** từ tín hiệu MEG trên bộ dữ liệu **LibriBrain 2025**.

- **Thành viên:** Trương Hữu Quốc Gia Bình (2310314), Nguyễn Hữu Cầu (2352129)
- **Giảng viên hướng dẫn:** Trần Tuấn Anh, Mai Xuân Toàn, Trần Hồng Tài

## Cấu trúc thư mục

```text
.
├── src/                    # Mã nguồn chính (pipeline, bootstrap, vẽ biểu đồ)
│   ├── meg_pipeline.py
│   ├── analysis_bootstrap.py
│   └── make_figures.py
├── tests/                  # Kiểm thử đơn vị (pytest)
│   ├── conftest.py
│   ├── test_pipeline.py
│   └── test_analysis.py
├── scripts/                # Script cài đặt và chạy local trên Windows
│   ├── setup_local.ps1
│   └── run_local.ps1
├── notebooks/              # Notebook chạy trên Google Colab (T4 GPU)
│   └── DATH_MEG_Colab.ipynb
├── data/                   # Dữ liệu LibriBrain tải về (gitignored)
├── results/                # Kết quả thí nghiệm (CSV, JSON, test_predictions, best.pt)
├── figures/                # Biểu đồ xuất ra cho báo cáo
├── checkpoints/            # Thư mục lưu checkpoint chọn lọc để nộp
├── report/                 # Đặt template LaTeX báo cáo cuối kỳ tại đây
├── docs/                   # Tài liệu kế hoạch môn học, tiến độ, việc còn thiếu
├── archive/                # Tài liệu/notebook Colab & tuần 7 cũ
├── pyproject.toml
└── requirements.txt
```

## Chạy trên Google Colab (khuyên dùng nếu không muốn tải 17 GB về máy)

1. Mở [notebooks/DATH_MEG_Colab.ipynb](notebooks/DATH_MEG_Colab.ipynb) trên Google Colab (chọn **T4 GPU**).
2. `git clone` repo (hoặc upload thư mục `src/` và `tests/`).
3. Chạy các ô theo thứ tự, bật lưu sang Google Drive ở ô cuối để không mất `results/` và `best.pt`, sau đó tải `DATH_MEG_results.zip` giải nén vào thư mục `results/` và `figures/` của repo này.

## Cài đặt môi trường Local (Windows + NVIDIA GPU)

1. Tạo môi trường ảo `.venv` và cài PyTorch CUDA + các thư viện cần thiết:
   ```powershell
   .\scripts\setup_local.ps1
   ```
   *(Nếu chỉ chạy CPU, thêm `-CpuOnly`.)*

2. Kiểm tra nhanh bằng unit tests:
   ```powershell
   .\scripts\run_local.ps1 -Stage test
   ```

> **GPU 8 GB (vd. RTX 4060/5060 Laptop):** kho dữ liệu 30 bản ghi cần ~8,3 GB nên không vừa VRAM. Pipeline tự phát hiện và giữ dữ liệu trên RAM (cần máy ≥ 16 GB RAM), chỉ chuyển từng lô lên GPU; có thể ép bằng `--store-device cpu`. RTX 50xx cần PyTorch bản `cu128` trở lên (script cài đặt đã dùng `cu128`).

## Chạy toàn bộ pipeline Local

```powershell
# 1. Chạy thử pipeline với dữ liệu giả lập (~1–2 phút)
.\scripts\run_local.ps1 -Stage selftest

# 2. Tải dữ liệu thật (30 bản ghi train + val + test, ~17 GB)
.\scripts\run_local.ps1 -Stage download -TrainRuns 30

# 3. Chạy tất cả thí nghiệm (tự bỏ qua thí nghiệm đã có test.json)
.\scripts\run_local.ps1 -Stage run-all -TrainRuns 30 -Device auto

# 4. Tổng hợp bảng, tính bootstrap 95% CI và vẽ biểu đồ
.\scripts\run_local.ps1 -Stage postprocess
```

Hoặc chạy gộp tất cả các bước:
```powershell
.\scripts\run_local.ps1 -Stage all -TrainRuns 30
```

## Các cấu hình thí nghiệm

| Mã | Chuẩn hóa | PCA | Trọng số lớp | Tăng cường | Mẫu |
| --- | --- | --- | --- | --- | --- |
| `A0` | — | — | — | — | Luôn đoán lớp phổ biến nhất |
| `A1` | `global` | 64 | Không | Không | Từng cửa sổ |
| `A2` | `global` | Không (306) | Không | Không | Từng cửa sổ |
| `A3` | `instance` | 64 | Không | Không | Từng cửa sổ |
| `A4` | `instance` | 64 | `1/sqrt(n)` | Không | Từng cửa sổ |
| `A5` | `instance` | 64 | `1/sqrt(n)` | Có | Từng cửa sổ |
| `G100` | `instance` | 64 | Không | Không | Trung bình 100 cửa sổ cùng âm vị (phoneme) |
