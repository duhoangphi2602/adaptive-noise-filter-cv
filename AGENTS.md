# AGENTS.md — Quy tắc triển khai & Nghiệm thu Project

Mọi agent (chính, subagent, reviewer) khi làm việc trong repository `adaptive-noise-filter-cv` **bắt buộc** tuân thủ 6 nguyên tắc sau:

## 1. Verify trước khi hành động (Zero-Assumption, Verify-First)
- Trước khi sửa code, cấu hình hay chạy lệnh, phải đọc và xác thực trực tiếp trạng thái thực tế bằng tool (`read_file`, `search_files`, `terminal`):
  - Cấu trúc module, signature, quy ước `dtype` và edge cases trong `docs/spec.md`, `docs/architecture.md`, `docs/evaluation.md`.
  - Tham số thực tế trong `configs/default.yaml` và dependencies trong `pyproject.toml` / `uv.lock`.
  - Môi trường chạy cô lập trong `.venv/` qua `uv run ...` (tuyệt đối không cài gói ra Python hệ điều hành).
- Cấm suy đoán tên hàm, đường dẫn, tham số hoặc giả định kết quả chưa chạy thực tế.

## 2. Ưu tiên nguồn từ Tài liệu học (Course-Docs-First)
- Khi triển khai thuật toán, công thức toán học, ngưỡng phát hiện nhiễu, phương pháp lọc hay tiêu chuẩn đánh giá:
  1. **Ưu tiên số 1:** Đối chiếu tài liệu môn học **Image Processing** (ClickUp Doc `📚 Kiến thức môn học: Xử lý ảnh`, các slide PDF chương 02–14 và Labs `Day 1`–`Day 8`, `Kiểm tra` trên Google Drive) cùng bộ spec dự án (`docs/`).
  2. **Ưu tiên số 2:** Tài liệu chính thức của thư viện đang dùng (`OpenCV`, `SciPy`, `scikit-image`, `NumPy`).
- Nếu cần điều chỉnh công thức/tham số so với slide lý thuyết để phù hợp thực tế kỹ thuật (ví dụ chuẩn hóa `float32 [0, 1]`, xử lý biên, hiệu năng), phải ghi rõ lý do trong docstring/comment và đối chiếu lại với `docs/spec.md`.

## 3. Mục tiêu cuối & Mức nghiệm thu cho từng bước (Step Goal & Acceptance Gate)
- Trước khi bắt đầu mỗi bước triển khai, phải định nghĩa rõ:
  - **Mục tiêu cuối (End Goal):** Kết quả cụ thể của bước đó (module/file/tính năng nào hoàn thiện).
  - **Mức nghiệm thu (Acceptance Criteria):** Các tiêu chí định lượng, kiểm chứng được (ví dụ: khớp signature trong `docs/spec.md`, `uv run ruff check src/ tests/ app/` đạt 0 lỗi, `uv run pytest -v` pass 100%, coverage đạt ngưỡng, chỉ số PSNR/SSIM/latency hợp lệ trên test synthetic).
- **Quy tắc hoàn thành:** Chỉ được coi là xong khi **đạt 100% mức nghiệm thu** dựa trên output thực thi thật sau lần chỉnh sửa cuối cùng. Không báo hoàn thành nếu mới viết xong code mà chưa chạy kiểm chứng.

## 4. Agent Review độc lập & Vòng lặp làm lại (Independent Review & Rework)
- Sau khi agent triển khai (Implementer) hoàn thành một bước/module và tự chạy pass lint + test:
  - **Bắt buộc** có **1 Reviewer Agent độc lập** (chạy ở ngữ cảnh tách biệt với agent viết code) kiểm tra lại toàn bộ diff và kết quả test.
  - **Checklist của Reviewer Agent:**
    1. Đúng công thức/nguyên lý từ **tài liệu học** và `docs/spec.md` / `docs/architecture.md`.
    2. Đúng quy ước `dtype` (`float32 [0, 1]` nội bộ, trả về `dtype` gốc), xử lý ảnh 2D/3D/edge cases.
    3. Không lọt gói ra ngoài `.venv/`, không hardcode kết quả, không làm suy yếu assertion trong test.
    4. `ruff` và `pytest` chạy thật sau sửa đổi cuối cùng đều pass.
- Nếu Reviewer Agent kết luận **CHƯA ĐẠT / CẦN SỬA**: Implementer bắt buộc quay lại sửa đúng các điểm bị chỉ ra, chạy lại toàn bộ kiểm chứng và gửi Reviewer Agent duyệt lại. Chỉ khi Reviewer xác nhận **PASS** mới được chốt hoàn thành bước.

## 5. Quy trình Branch, Self-Review, Local CI Parity & Merge Gate
- **Branch Workflow:** Luôn tạo nhánh riêng (`git checkout -b <branch>`) trước khi sửa code; tuyệt đối cấm sửa trực tiếp trên `main`.
- **Chiến lược kiểm thử 2 tầng:** Mọi thay đổi bắt buộc có đủ:
  1. **Unit Test** cho tính năng/thuật toán mới và các edge cases.
  2. **Integration / Sync Test** đảm bảo tương thích và đồng bộ chéo với toàn bộ tính năng cũ (ví dụ Burst + `return_intermediates`, CLI flags, ma trận ưu tiên cấu hình, `(H, W, 1)` qua pipeline).
- **Self-Review & Hygiene:** Trước khi gửi duyệt, bắt buộc kiểm tra `git diff --stat` và `git status --short`, dọn sạch file nháp / file untracked ngoài phạm vi nhiệm vụ.
- **Local CI Parity (ngưỡng cứng 100%):** Bắt buộc chạy thật trong `.venv/` qua `uv run` sau lần chỉnh sửa cuối cùng:
  1. `uv lock --check`
  2. Kiểm tra `requirements*.txt` khớp `uv.lock` (nếu có thay đổi dependency)
  3. `uv run ruff check src/ tests/ app/` (0 lỗi)
  4. `uv run pytest -v --cov=noise_filter_cv --cov-report=term-missing --cov-fail-under=85` (pass 100%, coverage >= 85%)
  5. CLI smoke test: `uv run python -m noise_filter_cv.pipeline --help`
- **Merge Gate:** Chỉ được commit & merge Pull Request vào `main` sau khi **Independent Reviewer Agent** (chạy ở phiên tách biệt) chốt **PASS** và CI trên PR xanh 100%.

## 6. Chiến lược Nhánh Triển khai & Release (`main` vs `deploy/streamlit-cloud`)
- **Hai nhánh dài hạn:**
  - `main`: Nguồn sự thật cho CI/CD; `pyproject.toml` và `requirements.txt` chỉ giữ **core dependencies** (không đưa `[ocr]` / `[demo]` vào `[project.dependencies]`).
  - `deploy/streamlit-cloud`: Nhánh triển khai production riêng cho bản demo live tại `https://ocr-filter-studio.streamlit.app/`, có thêm các gói `[ocr]` (`rapidocr-onnxruntime>=1.3.0`) và `[demo]` (`streamlit>=1.38.0`, `plotly>=5.22.0`, `pillow>=10.0.0`) trong `[project.dependencies]`.
- **Quy tắc một chiều (BẮT BUỘC):** **TUYỆT ĐỐI KHÔNG** merge `deploy/streamlit-cloud` ngược về `main` (chỉ đồng bộ một chiều `main` → `deploy/streamlit-cloud`).
- **Local CI Parity trước khi merge vào `main`:** Với mọi thay đổi code/config/dependency, chạy đầy đủ trước khi merge: `uv lock --check`, `uv export` diff = 0 trên `requirements.txt` và `requirements-dev.txt`, `uv run ruff check src/ tests/ app/`, `uv run pytest -v --cov=noise_filter_cv --cov-report=term-missing --cov-fail-under=85`, và CLI smoke test (`uv run python -m noise_filter_cv.pipeline --help`).
- **Dọn nhánh ngắn hạn:** Sau khi merge xong các nhánh `feat/*`, `fix/*`, `docs/*` (hoặc `chore/*`), bắt buộc xóa nhánh đã merge cả local (`git branch -d <branch>`) lẫn remote (`git push origin --delete <branch>` nếu đã push).
- Xem hướng dẫn đồng bộ triển khai & release chi tiết tại [`docs/deployment.md`](docs/deployment.md).

