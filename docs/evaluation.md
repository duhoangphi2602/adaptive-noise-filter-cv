# Giao thức Đánh giá & Benchmark (`docs/evaluation.md`)

Tài liệu này quy định chuẩn mực tạo dữ liệu kiểm thử, chỉ số đánh giá và kỷ luật chống rò rỉ dữ liệu cho `noise-filter-cv`.

---

## 1. Dữ liệu & Tạo tập Synthetic

- **Ảnh gốc sạch (`data/raw/`):** Tập ảnh đa dạng kịch bản (chân dung/vùng phẳng, kiến trúc/nhiều cạnh sắc nét, texture tự nhiên, ảnh thiếu sáng).
- **Tập tổng hợp (`data/synthetic/`):** Sinh từ `data/raw/` với seed cố định (reproducible) theo 4 nhóm kịch bản:
  1. **Salt & Pepper:** Tỉ lệ nhiễu $p \in \{0.02, 0.05, 0.15, 0.30\}$.
  2. **Gaussian:** Độ lệch chuẩn $\sigma \in \{5, 10, 20, 35, 50\}$ (thang `0–255`).
  3. **Mixed (S&P + Gaussian):** Kết hợp $p \in \{0.05, 0.10\}$ và $\sigma \in \{10, 25\}$.
  4. **Burst:** Chuỗi $N \in \{3, 5, 7\}$ frame có dịch chuyển nhỏ (tịnh tiến / xoay nhẹ) + nhiễu Gaussian độc lập trên từng frame.

---

## 2. Chỉ số đánh giá (Metrics)

| Nhóm | Chỉ số | Mục tiêu |
|---|---|---|
| Độ trung thực tín hiệu | **PSNR (dB)** | Càng cao càng tốt (so sánh với ảnh gốc sạch trong `data/raw/`) |
| Độ tương đồng cấu trúc | **SSIM** (`[0, 1]`) | Đánh giá khả năng giữ cạnh và texture |
| Hiệu năng thực thi | **Latency trung bình / ảnh (ms)** | Đo riêng lẻ cho single-frame (Wiener/Bilateral/NLM) và burst-mode |
| Độ chính xác phân loại | **Classification Accuracy / $\hat{\sigma}$ MAE** | Kiểm chứng `NoiseClassifier` nhận diện đúng loại nhiễu & ước lượng sát $\sigma$ thực |

---

## 3. So sánh Baseline & Ablation Study

Mỗi báo cáo benchmark phải đối chiếu ít nhất các cấu hình sau trên cùng tập ảnh:
1. **No-filter Baseline:** Ảnh nhiễu chưa lọc.
2. **Single-filter Baselines:** Ép chạy cố định `wiener`, `bilateral`, `nlm`, hoặc `adaptive_median`.
3. **Full Adaptive Pipeline (`mode: auto`):** Tự động phân loại + định tuyến + khử tuần tự (với Mixed noise).
4. **Ablation:** Kiểm chứng tác động của **khử tuần tự S&P → Gaussian** so với chạy ngược lại, và tác động của **CLAHE sau khử nhiễu** so với trước khử nhiễu.

---

## 4. Kỷ luật chống rò rỉ dữ liệu (Anti-Data Leakage)

- **Tách biệt tập tinh chỉnh và tập đánh giá:** Không tinh chỉnh ngưỡng `configs/default.yaml` trên chính các ảnh dùng để báo cáo kết quả cuối cùng.
- **Kiểm soát ảnh gần trùng lặp (Near-duplicate):** Nếu ảnh gốc trong `data/raw/` được trích xuất từ cùng một cảnh/video hoặc burst, các biến thể của cùng cảnh đó chỉ được nằm ở **một** phía (tập tuning hoặc tập test), không chia đôi qua hai tập.
- **Cố định seed:** Mọi script sinh nhiễu trong `data/synthetic/` phải ghi nhận random seed để kết quả benchmark có thể tái lập 100%.
