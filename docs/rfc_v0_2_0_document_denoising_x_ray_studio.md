# RFC v0.2.0: Document Denoising & X-Ray Studio for OCR

- **Repository:** `adaptive-noise-filter-cv`
- **Phiên bản mục tiêu:** `v0.2.0`
- **Trạng thái:** Approved by Tech Lead (Sẵn sàng chạy Phase 0 — Spec Sync)
- **Tài liệu liên quan:** `AGENTS.md`, `docs/architecture.md`, `docs/spec.md`, `docs/evaluation.md`

---

## 1. Bối cảnh & Mục tiêu nâng cấp

Phiên bản `v0.1.0` đã hoàn thiện lõi xử lý ảnh thích ứng (`NoiseClassifier`, `Adaptive Median`, `Wiener/Bilateral/NLM`, `Burst Alignment` có fallback `Phase Correlation`, `CLAHE`, `Sharpening` và khung `Benchmark`).

Phiên bản `v0.2.0` nâng cấp dự án theo hướng **Document Denoising & X-Ray Studio for OCR** nhằm:
1. Giải quyết bài toán thực chiến của môn Xử lý ảnh: phục hồi ảnh tài liệu, hóa đơn, trang sách bị nhiễu (Salt & Pepper, Gaussian, Mixed), thiếu sáng/bóng đổ và chụp rung tay (Burst) để tăng độ chính xác nhận diện chữ (**OCR**).
2. Nâng cao tính giải thích trực quan (**Visual Explainability / X-Ray**) giúp người dùng và hội đồng quan sát rõ từng mắt xích thuật toán.
3. Giữ nguyên 100% độ tinh gọn của gói lõi, không phá vỡ kiến trúc, unit test và CI/CD của `v0.1.0`.

---

## 2. Scope Lock & Nguyên tắc Bất di bất dịch (Guardrails)

### 2.1. Phạm vi triển khai (IN-SCOPE)
- **M1 — Document-Safe Classifier (`classifier/detector.py`):** Chống nhận nhầm nét chữ mảnh/dấu tiếng Việt thành nhiễu Salt & Pepper; lọc patch bão hòa biên (lề giấy trắng/đen tinh) khi ước lượng $\hat{\sigma}$; trả về tùy chọn bản đồ chẩn đoán (`sp_mask`, chỉ số độ sáng/tương phản).
- **M2 — Document Illumination Normalization (`preprocessing/illumination.py`):** Khử bóng đổ / ánh sáng không đều trên tài liệu bằng kỹ thuật Xử lý ảnh thuần (ước lượng và chia nền trên `float32 [0, 1]`).
- **M3 — Auto-CLAHE & X-Ray Trace (`pipeline.py`, `configs/default.yaml`):** Hiện thực hóa `clahe.mode` (`off | on | auto`) theo ngưỡng định lượng; bổ sung `return_intermediates` và `step_overrides` vào `AdaptiveNoiseFilterPipeline.run()`.
- **M4 — Document Dataset & OCR Benchmark (`metrics/ocr_eval.py`, `metrics/benchmark.py`):** Bổ sung tập tài liệu sạch + ground-truth text, kịch bản suy biến tài liệu (bóng đổ + nhiễu + Document Burst) và đo `CER`, `WER`, `mean_ocr_confidence` song song với `PSNR`, `SSIM`, `Latency`.
- **M5 — Demo Studio 3 Tab (`app/`):** Giao diện tách biệt khỏi lõi gồm:
  1. *Document Studio & X-Ray:* Tải ảnh/bơm nhiễu, bật/tắt từng bước, xem ảnh trung gian + `sp_mask`, kính lúp soi nét chữ, bảng Diff OCR Trước/Sau.
  2. *Burst Document Lab:* Tải 3–7 ảnh chụp đêm rung tay, hiện telemetry căn chỉnh (`ORB+Homography` hoặc `Fallback Phase Correlation`).
  3. *Benchmark & Ablation Viewer:* Hiển thị biểu đồ `PSNR / SSIM / CER` từ báo cáo JSON.

### 2.2. Phạm vi loại bỏ (OUT-OF-SCOPE)
- Không tích hợp YOLO11, Segmentation, ByteTrack, xử lý Video 30 FPS.
- Không làm Line Counter/ROI, làm mờ biển số, xóa nền/cutout, hay Auto-label COCO.

### 2.3. 4 Nguyên tắc Guardrails
1. **Bảo vệ CI/CD đa nền tảng:** Thư viện OCR (`RapidOCR` ONNX chạy CPU) và Web UI bắt buộc nằm trong optional extras của `pyproject.toml` (ví dụ `[ocr]`, `[demo]`), không đưa vào `dependencies` lõi. Mọi thay đổi dependency phải đồng bộ `uv.lock`, `requirements.txt`, `requirements-dev.txt`.
2. **Tương thích ngược 100%:** Toàn bộ API, giá trị mặc định và bộ `pytest` của `v0.1.0` phải tiếp tục pass mà không sửa yếu assertion.
3. **Spec đi trước Code:** Cập nhật `docs/architecture.md`, `docs/spec.md`, `docs/evaluation.md` và được duyệt xong mới sửa `src/`.
4. **Tuân thủ `AGENTS.md`:** Verify-First → Course-Docs-First → Thực thi trong `.venv` qua `uv run` → Independent Reviewer Agent duyệt **PASS** sau mỗi Phase.

---

## 3. Lộ trình Triển khai & Cổng Nghiệm thu (Phased Delivery)

| Phase | Nội dung chính | Cổng nghiệm thu (Exit Criteria) |
|---|---|---|
| **Phase 0** | **Spec Sync:** Cập nhật `docs/architecture.md`, `docs/spec.md`, `docs/evaluation.md` (chưa sửa `src/`). | Khớp 100% với RFC v0.2.0; Tech Lead duyệt PASS. |
| **Phase 1** | **Core DIP Upgrade (M1 + M2 + M3):** Vá `detector.py`, thêm `illumination.py`, nâng cấp `pipeline.py` & `configs/default.yaml`, viết unit test văn bản. | `uv run ruff check src/ tests/` = 0 lỗi; `uv run pytest -v` pass 100%; Reviewer Agent duyệt PASS. |
| **Phase 2** | **Dataset & OCR Benchmark (M4):** Tạo bộ tài liệu `data/raw/` (tách tuning/test), thêm `ocr_eval.py`, chạy Ablation Study (PSNR/SSIM/CER). | Reproducible theo seed; không data leakage; chứng minh giảm `CER`; CI xanh; Reviewer Agent duyệt PASS. |
| **Phase 3** | **Demo Studio (M5):** Xây giao diện 3 tab trong `app/` và cập nhật `README.md`. | Chạy mượt local với ảnh đơn, ảnh bóng đổ/nhiễu và Burst 3–5 ảnh; không phá Docker/CI; nghiệm thu trực tiếp. |