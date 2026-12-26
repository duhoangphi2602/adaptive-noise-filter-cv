# Agent Prompt Playbook (`v0.2.0`)

Tài liệu này chứa bộ Prompt chuẩn để điều phối **Implementation Agent** và **Independent Reviewer Agent** theo từng Phase. Copy đúng Prompt của Phase hiện tại và chỉ mở Phase kế tiếp sau khi Reviewer Agent chốt **PASS**.

---

## 1. Prompt Phase 0 — Spec Sync (Chỉ cập nhật `docs/`, chưa viết code)

```text
Bạn là Implementation Agent nâng cấp repo `adaptive-noise-filter-cv` lên v0.2.0 theo `docs/rfc_v0.2.0_document_ocr_studio.md`.

Bắt buộc tuân thủ `AGENTS.md`: Verify-First, Course-Docs-First, không tự ý giả định.

Nhiệm vụ duy nhất của Phase 0 (Spec Sync Only):
1. Đọc kỹ: `AGENTS.md`, `docs/rfc_v0.2.0_document_ocr_studio.md`, `pyproject.toml`, `.github/workflows/ci.yml`, `configs/default.yaml`, `docs/architecture.md`, `docs/spec.md`, `docs/evaluation.md`, và các file liên quan trong `src/noise_filter_cv/`.
2. Tuyệt đối CHƯA sửa bất kỳ file nào trong `src/` hoặc `tests/`.
3. Cập nhật `docs/architecture.md`, `docs/spec.md`, `docs/evaluation.md` để đặc tả chi tiết 5 gói M1–M5 trong RFC v0.2.0:
   - M1: Cơ chế chống nhận nhầm chữ mảnh/dấu tiếng Việt thành S&P; lọc patch bão hòa biên trong `_flat_patch_sigma`; mở rộng `NoiseReport` (`sp_mask`, brightness/contrast stats).
   - M2: Module `preprocessing/illumination.py` chuẩn hóa ánh sáng nền cho tài liệu trên `float32 [0, 1]` và vị trí trong pipeline.
   - M3: `clahe.mode` (`off | on | auto`), `return_intermediates`, `step_overrides` trong `pipeline.py` (tương thích ngược 100% với v0.1.0).
   - M4: Optional extras (`[ocr]`, `[demo]`) trong `pyproject.toml`, `metrics/ocr_eval.py` (`CER`, `WER`, `mean_ocr_confidence`), kịch bản suy biến tài liệu & chống data leakage.
   - M5: Kiến trúc thư mục `app/` độc lập với lõi (3 tab: Studio X-Ray + Kính lúp + OCR Diff, Burst Document Lab, Benchmark Viewer) và đề xuất stack UI gọn nhẹ nhất.
4. Báo cáo lại: (a) danh sách mục đã cập nhật ở từng file `docs/`, (b) các điểm mơ hồ/rủi ro cần Tech Lead chốt trước Phase 1.
```

---

## 2. Prompt Phase 1 — Core DIP Upgrade (M1 + M2 + M3)

```text
Phase 0 đã được Tech Lead duyệt. Bắt đầu Phase 1: Core DIP Upgrade (M1 + M2 + M3).

Yêu cầu thực thi:
1. Triển khai đúng đặc tả đã chốt trong `docs/architecture.md` và `docs/spec.md`:
   - M1: Cập nhật `src/noise_filter_cv/classifier/detector.py`.
   - M2: Tạo `src/noise_filter_cv/preprocessing/illumination.py`.
   - M3: Cập nhật `src/noise_filter_cv/pipeline.py` và `configs/default.yaml`.
2. Giữ nguyên tương thích ngược 100% với API v0.1.0 và quy ước `float32 [0, 1]` nội bộ.
3. Viết thêm unit test trong `tests/` cho các case tài liệu:
   - Ảnh văn bản sạch (chữ mảnh, dấu câu, lề trắng tinh) KHÔNG bị báo giả S&P và KHÔNG bị ước lượng sai sigma.
   - Ảnh tài liệu có bóng đổ/ánh sáng không đều được chuẩn hóa nền ổn định.
   - `return_intermediates=True` và `step_overrides` hoạt động đúng `dtype` và edge cases.
4. Chạy kiểm chứng thật trong `.venv`:
   - `uv run ruff check src/ tests/`
   - `uv run pytest -v`
5. Dừng lại sau khi pass 100% và xuất báo cáo `git diff` + kết quả test để Independent Reviewer Agent kiểm duyệt.
```

---

## 3. Prompt Phase 2 — Document Dataset & OCR Benchmark (M4)

```text
Phase 1 đã PASS. Bắt đầu Phase 2: Document Dataset & OCR Benchmark (M4).

Yêu cầu thực thi:
1. Thêm optional extra `[ocr]` (ưu tiên `rapidocr-onnxruntime` chạy CPU) vào `pyproject.toml`, KHÔNG đưa vào `dependencies` lõi. Đồng bộ `uv.lock`, `requirements.txt`, `requirements-dev.txt` theo đúng kiểm tra của `.github/workflows/ci.yml`.
2. Triển khai `src/noise_filter_cv/metrics/ocr_eval.py` (tính `CER`, `WER`, `mean_ocr_confidence`) và cập nhật `src/noise_filter_cv/metrics/benchmark.py` hỗ trợ kịch bản suy biến tài liệu (bóng đổ + S&P + Gaussian + Mixed + Document Burst, cố định seed).
3. Tổ chức dữ liệu mẫu tài liệu trong `data/raw/` kèm ground-truth text, tách rõ tập tuning và tập test (chống data leakage theo `docs/evaluation.md`).
4. Chạy Ablation Study đối chiếu: Ảnh nhiễu gốc vs Lọc cố định (Wiener/NLM) vs CLAHE sai thứ tự vs Auto Pipeline v0.2.0; xuất báo cáo JSON/Markdown gọn gàng.
5. Chạy `uv run ruff check src/ tests/` và `uv run pytest -v`, báo cáo kết quả cho Reviewer Agent.
```

---

## 4. Prompt Phase 3 — Document Denoising & X-Ray Studio (M5)

```text
Phase 2 đã PASS. Bắt đầu Phase 3: Interactive Demo Studio (M5).

Yêu cầu thực thi:
1. Thêm optional extra `[demo]` vào `pyproject.toml` (đồng bộ lock/requirements).
2. Xây dựng ứng dụng trong thư mục `app/` (tách biệt hoàn toàn với lõi `src/noise_filter_cv/`) gồm đúng 3 tab:
   - Tab 1 (Document Studio & X-Ray): Upload ảnh hoặc bơm nhiễu thử nghiệm; công tắc Auto-Restore và nút bật/tắt từng bước pipeline; xem chuỗi ảnh trung gian + lớp phủ `sp_mask`; kính lúp soi nét chữ; bảng so sánh Diff kết quả OCR Trước vs Sau.
   - Tab 2 (Burst Document Lab): Upload 3–7 ảnh chụp thiếu sáng rung tay; hiển thị telemetry căn chỉnh (`ORB+Homography` hoặc `Fallback Phase Correlation`) và kết quả chữ sau khi gộp.
   - Tab 3 (Benchmark & Ablation): Đọc file báo cáo JSON từ Phase 2 để hiển thị biểu đồ `PSNR / SSIM / CER / Latency`.
3. Cập nhật `README.md` với hướng dẫn cài đặt optional extras (`[ocr]`, `[demo]`) và lệnh chạy app.
4. Kiểm tra CI, lint, pytest không bị ảnh hưởng và bàn giao cho Reviewer Agent.
```

---

## 5. Prompt cho Independent Reviewer Agent (Dùng cuối mỗi Phase)

```text
Bạn là Independent Reviewer Agent theo Mục 4 trong `AGENTS.md`. Bạn hoạt động độc lập và có quyền phủ quyết (`CHƯA ĐẠT`).

Hãy đọc toàn bộ `git diff`, đối chiếu với `docs/rfc_v0.2.0_document_ocr_studio.md`, `docs/architecture.md`, `docs/spec.md`, `docs/evaluation.md` và `AGENTS.md`. Kiểm tra nghiêm ngặt 6 tiêu chí:
1. Đúng bản chất Xử lý ảnh & Spec: Thứ tự pipeline, công thức khử bóng nền/CLAHE/lọc nhiễu, cơ chế chống báo giả trên chữ không hardcode.
2. Chuẩn `dtype` & Edge Cases: Nội bộ `float32 [0, 1]`, trả đúng `orig_dtype`, an toàn với ảnh 2D/3D/`(H, W, 1)`/ảnh nhỏ/ảnh hằng số/lề giấy trắng.
3. Tương thích ngược: API v0.1.0 và toàn bộ test cũ không bị phá vỡ hay làm yếu assertion.
4. An toàn CI/CD & Dependencies: Không cài gói ngoài `.venv/`; OCR/UI nằm trong optional extras; `uv.lock` và `requirements*.txt` đồng bộ.
5. Kiểm chứng thực thi thật: Có log chạy thật `uv run ruff check src/ tests/` và `uv run pytest -v` sau lần sửa cuối.
6. Kết luận rõ ràng: Chốt **PASS** hoặc **CHƯA ĐẠT** (liệt kê lỗi theo mức Critical / Major / Minor).
```