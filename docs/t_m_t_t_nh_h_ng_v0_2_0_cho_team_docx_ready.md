# TỔNG HỢP ĐỊNH HƯỚNG NÂNG CẤP ĐỒ ÁN v0.2.0
**Dự án:** `adaptive-noise-filter-cv` — **Document Denoising & X-Ray Studio for OCR**

---

## 1. Quyết định Chiến lược (Vì sao đổi hướng từ AI Studio sang Document OCR Studio?)
- **Giữ vững trọng tâm môn Xử lý ảnh:** Lõi thuật toán hiện tại (`v0.1.0`) đã hoàn thiện rất tốt (vector hóa OpenCV/NumPy, có test & CI/CD). Việc ôm đồm YOLO11/ByteTrack/Video 30 FPS sẽ làm loãng đề tài và phá vỡ điểm mạnh nhất của lõi là `Burst Alignment` và `NLM`.
- **Không đập đi xây lại:** Kế thừa 100% codebase hiện có, chỉ vá 3 điểm yếu khi xử lý ảnh văn bản, bổ sung khử bóng nền + kiểm chứng OCR và bọc giao diện X-quang để demo thuyết phục.

---

## 2. Cấu trúc Thư mục `docs/` Đề xuất trong Repo
| File trong `docs/` | Trạng thái | Vai trò |
|---|---|---|
| `docs/rfc_v0.2.0_document_ocr_studio.md` | **Thêm mới** | Nguồn chân lý duy nhất (Scope Lock, 5 gói M1–M5, 4 Phase). |
| `docs/agent_playbook_v0.2.0.md` | **Thêm mới** | Bộ Prompt chuẩn giao việc cho Coding Agent & Reviewer Agent. |
| `docs/team_brief_docx_ready.md` | **Thêm mới** | Bản tóm tắt ngắn gọn cho thành viên đọc / xuất file Word (`.docx`). |
| `docs/architecture.md` | **Cập nhật (Phase 0)** | Bổ sung luồng `Illumination Normalization`, `Auto-CLAHE` và `X-Ray Trace`. |
| `docs/spec.md` | **Cập nhật (Phase 0)** | Bổ sung API `M1–M3`, `ocr_eval.py` và cấu trúc optional extras. |
| `docs/evaluation.md` | **Cập nhật (Phase 0)** | Bổ sung bộ dữ liệu tài liệu và chỉ số `CER / WER / OCR Confidence`. |

---

## 3. Tóm tắt 5 Gói Công việc Nâng cấp (M1–M5)
1. **M1 — Vá bộ phân loại nhiễu cho văn bản (`detector.py`):** Phân biệt đốm nhiễu xung cô lập với nét chữ/dấu tiếng Việt; bỏ qua lề giấy trắng bão hòa khi ước lượng $\hat{\sigma}$; xuất bản đồ `sp_mask` cho X-Ray.
2. **M2 — Khử bóng đổ tài liệu (`illumination.py`):** Chuẩn hóa ánh sáng nền không đều cho ảnh chụp hóa đơn/trang sách bằng kỹ thuật Xử lý ảnh thuần.
3. **M3 — Auto-CLAHE & X-Ray Trace (`pipeline.py`):** Tự động bật CLAHE khi ảnh thiếu sáng/tương phản thấp; cho phép UI bật/tắt từng bước và xem ảnh trung gian.
4. **M4 — Bộ dữ liệu & Benchmark OCR (`ocr_eval.py`):** Tạo tập tài liệu sạch + ground-truth text, chạy Ablation Study so sánh `PSNR`, `SSIM`, `Latency` và `CER` (tỷ lệ lỗi ký tự OCR).
5. **M5 — Giao diện Demo 3 Tab (`app/`):**
   - *Tab 1:* Studio & X-Ray (Kính lúp soi nét chữ, bật/tắt bước, xem `sp_mask`, so sánh OCR Trước/Sau).
   - *Tab 2:* Burst Document Lab (Gộp 3–7 ảnh chụp đêm rung tay, hiện phương pháp căn chỉnh).
   - *Tab 3:* Benchmark & Ablation (Biểu đồ so sánh kết quả thực nghiệm).

---

## 4. Quy trình Làm việc 4 Phase (Team + AI Agent)
- **Phase 0 (Spec Sync):** Agent chỉ cập nhật `docs/` → Tech Lead duyệt.
- **Phase 1 (Core DIP):** Code M1–M3 + unit test văn bản → `ruff` & `pytest` xanh → Reviewer Agent duyệt PASS.
- **Phase 2 (Dataset & OCR):** Tạo data mẫu + chạy Benchmark OCR (tách optional extra `[ocr]`) → Reviewer Agent duyệt PASS.
- **Phase 3 (Demo Studio):** Làm giao diện 3 tab trong `app/` (tách optional extra `[demo]`) → Nghiệm thu demo.