# Tab 3 — `Benchmark & Ablation Viewer`: Hướng dẫn trực quan Step-by-Step, Kịch bản Demo & Use Cases

Tài liệu hướng dẫn trình diễn **Tab 3 (`Benchmark & Ablation Viewer`)** của ứng dụng **Document Denoising & X-Ray Studio** (`app/tabs/benchmark_viewer.py`).

- **Live Demo:** https://ocr-filter-studio.streamlit.app/ *(bấm mục `Benchmark & Ablation Viewer` trên Top Navigation Header)*
- **Chạy cục bộ:** `uv run streamlit run app/main.py`
- **Bản Word đầy đủ ảnh (để in / nộp báo cáo):** [`tab3-benchmark-ablation-viewer.docx`](tab3-benchmark-ablation-viewer.docx)
- **Tài liệu liên quan:** [`docs/demo-guides/README.md`](README.md) · [`tab1-document-studio-xray.md`](tab1-document-studio-xray.md) · [`tab2-burst-document-lab.md`](tab2-burst-document-lab.md) · [`docs/evaluation.md`](../evaluation.md)

---

## 1. Mục tiêu & Đối tượng sử dụng của Tab 3

Tab 3 là trung tâm **kiểm chứng định lượng & bảo vệ đồ án** — cho phép giảng viên và người dùng đối chiếu minh bạch giữa pipeline thích nghi (`adaptive_auto_v020`), phiên bản trước (`adaptive_auto_v010`), 3 bộ lọc đơn cố định (`single_wiener`, `single_bilateral`, `single_nlm`) và 3 thí nghiệm cắt bỏ/đảo thứ tự (`ablation_*`):

1. **Thứ tự ưu tiên nguồn báo cáo thông minh:** Tự động nạp theo thứ tự **`inapp`** (kết quả vừa chạy trực tiếp) → **`local`** (`data/outputs/benchmark_report.json`) → **`bundled`** (`app/assets/sample_benchmark_report.json`), hoặc ghi đè bằng file JSON do người dùng tải lên.
2. **Đa chiều đánh giá:** Lọc 6 nhóm kịch bản (`all`, `salt_pepper`, `gaussian`, `mixed`, `shadow`, `burst`) × 6 chỉ số (`PSNR`, `SSIM`, `Latency`, `CER`, `WER`, `OCR Confidence`) trên biểu đồ Plotly tương tác.
3. **Minh bạch EN vs VI:** Tách riêng thống kê OCR theo ngôn ngữ để lý giải rõ vì sao model mặc định `ch_v4` (`PP-OCRv4 ch`) đọc tốt tiếng Anh nhưng hay rơi dấu thanh tiếng Việt (khắc phục bằng `vi_v6` / `--ocr-profile vi_v6`).
4. **An toàn trước dữ liệu rỗng/lỗi:** Xử lý êm ái cả 2 tình huống biên (`mean_cer` toàn `None` khi tắt OCR, và file JSON sai cú pháp) mà không văng traceback.

---

## 2. Hướng dẫn cầm tay chỉ việc từng bước (8 ảnh Infographic tiếng Việt chi tiết)

Mỗi ảnh đều có **thanh tiêu đề `#0F172A`**, **khung/oval/mũi tên đỏ `#FF1E1E` đánh số**, và **bảng chú thích 2 cột tiếng Việt ngay dưới ảnh** giải thích **(a) Tên thành phần**, **(b) Chức năng là gì**, và **(c) Khi thay đổi / bấm thì kết quả ra sao**.

### Step 1 — Tổng quan Tab 3, Nguồn dữ liệu, Metadata & Executive Takeaways (`①` → `⑧`)
- **`①` Top Nav `Benchmark & Ablation Viewer`:** Chuyển sang Tab 3 từ bất kỳ tab nào (giữ nguyên trạng thái Tab 1/2).
- **`②` `Upload benchmark_report.json (optional)`:** Tải báo cáo JSON tùy chỉnh sinh bởi CLI.
- **`③` `Include OCR Evaluation (slower)`:** Toggle bật/tắt chấm RapidOCR khi chạy In-App Quick Benchmark.
- **`④` `OCR Profile` (`ch_v4` / `vi_v6`):** Chọn model nhận dạng chữ cho lần chạy In-App Quick Benchmark có bật OCR.
- **`⑤` `Run Quick In-App Benchmark`:** Chạy benchmark tổng hợp nhanh trong thư mục tạm (không sửa file repo).
- **`⑥` Banner `Active Report Source`:** `Local Report (data/outputs/benchmark_report.json)`.
- **`⑦` 4 KPI Metadata:** `Schema Version = 0.2.0` | `Seed = 42` | `Quick Mode = False` | `OCR Engine = rapidocr-onnxruntime==1.4.4`.
- **`⑧` 4 thẻ `Executive Takeaways`:** **`+8.74 dB`** (`adaptive_auto_v020`) | **`-0.051` EN CER** (`adaptive_auto_v020`) | **`+3.07 dB` Burst PSNR** | **`21 scenarios / 99 rows`**.

![Step 1: Tổng quan Tab 3, nguồn dữ liệu và KPI](images/tab3/step01-overview-controls-kpis.png)

---

### Step 2 — Thanh xuất báo cáo (`XLSX`/`CSV`/`JSON`) & Biểu đồ `All Scenarios × PSNR` (`①` → `⑤`)
- **`①` `Export Benchmark Report`:** 3 nút tải ngay báo cáo đang xem ra **Excel (`.xlsx`)**, **CSV**, hoặc **JSON**.
- **`②` `Scenario Group` (`All Scenarios`):** Bộ lọc đồng bộ cho cả biểu đồ Plotly lẫn bảng `Results Table`.
- **`③` `Chart Metric` (`Mean PSNR (dB — higher better)`):** Chọn 1 trong 6 chỉ số đánh giá.
- **`④` Biểu đồ cột nhóm Plotly:** Toàn cảnh **21 kịch bản** (`salt_pepper`, `gaussian`, `mixed`, `burst`, `document_*`), hỗ trợ hover, zoom và chụp PNG.
- **`⑤` Chú giải phương pháp & Ablation:** Bấm tên method trên legend để ẩn/hiện cột giúp so sánh cặp trực quan.

![Step 2: Thanh xuất báo cáo và biểu đồ All Scenarios PSNR](images/tab3/step02-chart-all-psnr.png)

---

### Step 3 — Lọc nhóm `Multi-Frame Burst` × `Mean SSIM` (`①` → `④`)
- **`①` `Scenario Group = Multi-Frame Burst`:** Chỉ giữ 6 kịch bản đa khung (`burst_n=3/5/7`, `document_burst_n=3/5/7`).
- **`②` `Chart Metric = Mean SSIM (higher better)`:** Trên `burst_n=3`, `adaptive_auto` nâng SSIM từ **`0.398 → 0.567`**.
- **`③` & `④` Cụm `document_burst_n=3/5/7`:** So với `no_filter` (`0.175`), **`adaptive_auto_v010`** đạt SSIM **`0.797`** (N=3) và **`adaptive_auto_v020`** đạt **`0.731`** nhưng PSNR cao vượt trội (**`16.18` vs `8.97 dB`** ở N=3) nhờ chuẩn hóa sáng `M2`.

![Step 3: Lọc nhóm Multi-Frame Burst theo Mean SSIM](images/tab3/step03-filter-burst-ssim.png)

---

### Step 4 — Lọc nhóm `Document Shadow & Combo` × `Mean OCR CER` (`①` → `④`)
- **`①` `Scenario Group = Document Shadow & Combo`:** Lọc 4 kịch bản bóng đổ và nhiễu phối hợp nặng nhất (`shadow`, `combo p=0.03/σ=10`, `combo p=0.08/σ=20`, `ocr_stress p=0.15/σ=25`).
- **`②` `Chart Metric = Mean OCR CER (lower better)`:** Đo tỷ lệ lỗi ký tự OCR (càng thấp càng tốt).
- **`③` Đối chiếu 9 phương pháp & Ablation:** Chứng minh trực tiếp thứ tự **`M1 → Gaussian → M2 → M3`** vượt trội hơn mọi bộ lọc đơn và ablation đảo thứ tự.
- **`④` Ca cực nặng `document_ocr_stress_p=0.15_sigma=25`:** `single_nlm` bị bết nét khiến CER tăng vọt lên **`0.575`** (tệ hơn `no_filter` **`0.340`**), còn **`adaptive_auto_v020`** kéo CER xuống **`0.185`**.

![Step 4: Lọc nhóm Document Shadow & Combo theo Mean OCR CER](images/tab3/step04-filter-shadow-cer.png)

---

### Step 5 — Phân tách OCR theo ngôn ngữ (`EN` vs `VI`) & Bảng kết quả 99 dòng (`①` → `⑤`)
- **`①` `OCR Language Breakdown (EN vs VI)`:** Kèm ghi chú rõ về `ch_v4` vs `vi_v6` (`--ocr-profile vi_v6`).
- **`②` English Documents (`EN`, 2 tài liệu: `doc_en_stamp_05.png`, `doc_en_table_04.png`):**
  - `adaptive_auto_v020` dẫn đầu: **`CER 0.070 → 0.018`**, **`WER 0.254 → 0.144`**, **`Conf 0.958 → 0.984`** *(so với `no_filter`)*.
- **`③` Vietnamese Documents (`VI`, 2 tài liệu: `doc_vi_invoice_01.png`, `doc_vi_note_02.png`):**
  - Vì `ch_v4` hay rơi dấu thanh nên nền CER cao hơn, nhưng `adaptive_auto_v020` vẫn tốt nhất: **`CER 0.243 → 0.230`**, **`WER 0.886 → 0.870`**, **`Conf 0.947`**.
- **`④` & `⑤` `Results Table (99 rows)`:** Bảng số liệu chi tiết hỗ trợ sắp xếp cột và cuộn ngang (`classification_accuracy`, `sigma_mae`, ...).

![Step 5: Phân tách OCR EN vs VI và bảng kết quả 99 dòng](images/tab3/step05-ocr-en-vi-breakdown.png)

---

### Step 6 — Chạy live `Run Quick In-App Benchmark` (`Quick Mode = True`, `①` → `⑤`)
- **`①` & `②` `Include OCR Evaluation = OFF` → bấm `Run Quick In-App Benchmark`:** Thực thi runner trong thư mục tạm, tuyệt đối không ghi đè file `data/outputs/benchmark_report.json`.
- **`③` Banner nguồn:** Tự chuyển sang `Active Report Source: In-App Quick Benchmark (Live Run)`.
- **`④` Metadata:** `Schema Version = 0.2.0` | `Seed = 42` | **`Quick Mode = True`** | **`OCR Engine = off`**.
- **`⑤` Executive Takeaways mới:** **`+9.81 dB`** (`adaptive_auto_v020`) | **`—` EN CER** *(do OCR tắt)* | **`+3.68 dB` Burst PSNR** | **`10 scenarios / 52 rows`**.

![Step 6: Chạy live Run Quick In-App Benchmark](images/tab3/step06-quick-inapp-benchmark.png)

---

### Step 7 — Edge Case: Chọn `Mean OCR CER` khi báo cáo không có OCR (`①` → `⑤`)
- **`①` & `②` `All Scenarios` × `Mean OCR CER (lower better)`** trên kết quả Quick Run (`OCR Engine = off`).
- **`③` Banner thông báo thân thiện:** `All values for mean_cer in group all are null/unavailable. Run benchmark with --with-ocr (or enable OCR above) to populate OCR metrics.` — không gọi biểu đồ lỗi, không văng traceback.
- **`④` & `⑤` Bảng EN/VI (`doc_en_stamp_05.png`, `doc_vi_invoice_01.png`):** Các cột OCR hiển thị `None` an toàn; phía dưới giữ nguyên `Results Table (52 rows)`.

![Step 7: Edge case chọn Mean OCR CER khi báo cáo không có OCR](images/tab3/step07-null-ocr-edge-case.png)

---

### Step 8 — Edge Case: Upload file `benchmark_report.json` bị lỗi cú pháp (`①` → `②`)
- **`①` File tải lên (`invalid_benchmark_report.json`, 23 B):** Nội dung cố tình hỏng cú pháp (`"{not valid json: [1, 2,"`).
- **`②` Error banner sạch:** `Malformed JSON file: Expecting property name enclosed in double quotes: line 1 column 2 (char 1)` — chỉ rõ vị trí lỗi JSON và dừng render phần biểu đồ an toàn. Bấm dấu `×` để gỡ file và quay lại nguồn trước đó.

![Step 8: Edge case upload file JSON sai cú pháp](images/tab3/step08-upload-invalid-json.png)

---

## 3. Năm Use Cases chi tiết (`UC-1` → `UC-5`)

| Use Case | Cấu hình / Kịch bản | Số liệu thực nghiệm đã kiểm chứng |
|---|---|---|
| **UC-1: Tổng quan bảo vệ đồ án** | Báo cáo đầy đủ (`local` / `bundled`, `seed=42`) | `21 scenarios / 99 rows`, `+8.74 dB` PSNR Gain, `-0.051` EN CER, `+3.07 dB` Burst PSNR |
| **UC-2: Chứng minh sức mạnh Burst** | `Multi-Frame Burst` × `Mean SSIM` | `burst_n=3`: `0.398 → 0.567`; `document_burst_n=3`: SSIM `0.175 → 0.731` (`v020`), PSNR `9.10 → 16.18 dB` |
| **UC-3: Chứng minh Ablation & ca Stress** | `Document Shadow & Combo` × `Mean OCR CER` | `ocr_stress`: `no_filter 0.340`, `single_nlm 0.575`, **`adaptive_auto_v020 0.185`** |
| **UC-4: Chạy kiểm chứng trực tiếp (Live)** | `Run Quick In-App Benchmark` (`OCR = OFF`) | `10 scenarios / 52 rows`, `+9.81 dB` PSNR Gain, `+3.68 dB` Burst PSNR, `Quick Mode = True` |
| **UC-5: Kiểm thử biên & xuất báo cáo** | `Mean OCR CER` khi `OCR = off` + upload JSON lỗi + Export | Banner `null/unavailable`, banner `Malformed JSON file`, xuất đủ `XLSX`/`CSV`/`JSON` |

---

## 4. Danh mục đầy đủ nút bấm & điều khiển → Kết quả thực tế

| Nhóm | Điều khiển | Phạm vi / Tùy chọn | Tác động thực tế |
|---|---|---|---|
| **Nguồn & Chạy live** | `Upload benchmark_report.json` | `.json` | Nạp báo cáo tùy chỉnh; tự kiểm tra cú pháp JSON/schema. |
| | `Include OCR Evaluation (slower)` | Toggle ON/OFF | Bật/tắt chấm RapidOCR khi chạy quick benchmark. |
| | `OCR Profile` | `ch_v4` / `vi_v6` | Chọn model nhận dạng chữ cho lần chạy live có bật OCR. |
| | `Run Quick In-App Benchmark` | Button | Chạy 10 kịch bản (52 dòng) trong thư mục tạm, không sửa file repo. |
| **Xuất dữ liệu** | `Download Excel (.xlsx)` / `CSV` / `JSON` | 3 nút | Tải đúng báo cáo đang xem (`full` hoặc `live run`). |
| **Bộ lọc & Biểu đồ** | `Scenario Group` | 6 nhóm (`all`, `salt_pepper`, `gaussian`, `mixed`, `shadow`, `burst`) | Lọc đồng bộ cả biểu đồ Plotly lẫn bảng `Results Table`. |
| | `Chart Metric` | 6 chỉ số (`PSNR`, `SSIM`, `Latency`, `CER`, `WER`, `OCR Conf`) | Đổi trục Y và tiêu đề biểu đồ kèm chiều tốt hơn (`higher/lower better`). |
| **Bảng chi tiết** | `EN` / `VI` Breakdown & `Results Table` | Sortable dataframe | Tra cứu nhanh từng phương pháp, ngôn ngữ và độ chính xác phân loại. |

---

## 5. Kịch bản thuyết trình trực tiếp (Bấm giờ)

### Bản nhanh 3 phút
| Mốc thời gian | Thao tác bấm | Lời thoại gợi ý |
|---|---|---|
| **0:00 – 0:45** | Mở Tab 3 *(Step 1 & 2)* | *"Tab 3 hiển thị báo cáo thực nghiệm thật gồm 21 kịch bản, 99 dòng: `adaptive_auto_v020` tăng trung bình `+8.74 dB` PSNR và giảm `-0.051` EN CER so với không lọc."* |
| **0:45 – 1:30** | Đổi `Multi-Frame Burst` × `Mean SSIM` *(Step 3)* | *"Trên nhóm đa khung, SSIM của tài liệu tăng từ `0.175` lên `0.731` (`v020`), đồng thời PSNR nhảy từ `9.10` lên `16.18 dB` nhờ chuẩn hóa sáng sau gộp khung."* |
| **1:30 – 2:15** | Đổi `Document Shadow & Combo` × `Mean OCR CER` *(Step 4)* → cuộn xem EN vs VI *(Step 5)* | *"Ở ca stress nặng nhất, lọc NLM cố định làm bết nét (`CER 0.575`), trong khi pipeline thích nghi kéo CER xuống còn `0.185`. Bên dưới cũng tách riêng EN (`0.070 → 0.018`) và VI (`0.243 → 0.230`) kèm giải thích `ch_v4` vs `vi_v6`."* |
| **2:15 – 3:00** | Bấm `Run Quick In-App Benchmark` *(Step 6)* → thử `Mean OCR CER` *(Step 7)* | *"Thầy/cô có thể bấm chạy trực tiếp trong thư mục tạm không đụng file repo (`10 scenarios / 52 rows`, `+9.81 dB`), và app xử lý êm ái nếu chọn chỉ số OCR khi chưa bật OCR."* |

---

## 6. Q&A phản biện thường gặp

1. **Hỏi:** *Tại sao `adaptive_auto_v010` có SSIM cao hơn `v020` ở `document_burst_n=3` (`0.797` vs `0.731`)?*
   - **Đáp:** Đây là đánh đổi có chủ đích: `v020` thêm bước chuẩn hóa ánh sáng nền `M2` giúp tăng vọt PSNR (`16.18` vs `8.97 dB`) và cải thiện khả năng đọc chữ ở nhiều kịch bản bóng đổ/nhiễu nặng (`document_shadow`, `document_ocr_stress`), đồng thời giữ SSIM cao vượt trội so với `no_filter` (`0.175`).
2. **Hỏi:** *Tại sao `CER` của tài liệu tiếng Việt (`VI`) trong báo cáo gốc lại cao (~`0.230–0.243`) hơn tiếng Anh (`0.018–0.070`)?*
   - **Đáp:** Báo cáo mặc định được sinh bằng `ch_v4` (`PP-OCRv4 ch`), vốn rất mạnh cho ký tự Latin tiếng Anh nhưng hay rơi dấu thanh tiếng Việt. Chuyển sang profile **`vi_v6`** (`PP-OCRv6 vi` hoặc CLI `--ocr-profile vi_v6`) sẽ khắc phục triệt để vấn đề dấu.
3. **Hỏi:** *Bấm `Run Quick In-App Benchmark` trên web có làm ghi đè kết quả nghiên cứu trong repo không?*
   - **Đáp:** Không. Runner luôn tạo `tempfile.TemporaryDirectory()` riêng và chỉ lưu kết quả vào `st.session_state["bench_inapp_report"]`.
4. **Hỏi:** *Tại sao `single_nlm` ở `document_ocr_stress` lại có CER tệ hơn cả ảnh chưa lọc (`0.575` vs `0.340`)?*
   - **Đáp:** Vì ảnh có tới `15%` nhiễu muối tiêu (`p=0.15`). Nếu không chạy `M1 Adaptive Median` trước để loại pixel cực trị `0/255`, bộ lọc Non-Local Means sẽ kéo nhòe các hạt muối tiêu thành mảng xám làm bết nét chữ.
