# Hướng dẫn Triển khai & Release (`docs/deployment.md`)

Tài liệu này mô tả chiến lược nhánh, quy trình đồng bộ lên **Streamlit Community Cloud** (`https://ocr-filter-studio.streamlit.app/`), vai trò các tệp cấu hình triển khai, checklist release phiên bản (`vX.Y.Z`), và cách chạy cục bộ.

---

## 1. Mô hình Nhánh & Quy tắc

Repository duy trì **2 nhánh dài hạn** và các **nhánh ngắn hạn** theo công việc:

| Nhánh | Loại | Vai trò | Dependencies trong `[project.dependencies]` |
|---|---|---|---|
| `main` | Dài hạn | Nguồn sự thật cho phát triển & GitHub Actions CI (`ubuntu-latest`, `windows-latest`, Python `3.10–3.12`) | **Core-only** (`requirements.txt` nhẹ, không gồm `[ocr]`/`[demo]`) |
| `deploy/streamlit-cloud` | Dài hạn | Nhánh production riêng cho Streamlit Community Cloud (`https://ocr-filter-studio.streamlit.app/`) | Core + `[ocr]` + `[demo]` |
| `feat/*`, `fix/*`, `docs/*`, `chore/*` | Ngắn hạn | Triển khai từng tính năng, bản vá hoặc tài liệu tách từ `main` | Theo `main` |

### Quy tắc bắt buộc
1. **Không sửa trực tiếp trên `main`:** Mọi thay đổi đều làm trên nhánh ngắn hạn, kiểm chứng xong mới merge vào `main`.
2. **Chỉ đồng bộ một chiều `main` → `deploy/streamlit-cloud`:** **TUYỆT ĐỐI KHÔNG** merge `deploy/streamlit-cloud` ngược về `main`. Nếu làm vậy sẽ kéo `[ocr]` và `[demo]` vào `[project.dependencies]` của `main` và làm lệch `requirements.txt` / CI.
3. **Dọn dẹp nhánh ngắn hạn sau merge:** Xóa nhánh đã merge ở local (`git branch -d <branch>`) và remote (`git push origin --delete <branch>` nếu đã push).

---

## 2. Quy trình Đồng bộ `main` → `deploy/streamlit-cloud`

Thực hiện sau khi các thay đổi trên `main` đã pass đầy đủ Local CI Parity và CI trên GitHub:

```bash
# 1. Chuyển sang nhánh triển khai và cập nhật theo remote
git checkout deploy/streamlit-cloud
git pull origin deploy/streamlit-cloud

# 2. Merge thay đổi mới nhất từ main vào deploy/streamlit-cloud
git merge --no-ff main
```

Nếu có conflict tại `pyproject.toml`, `uv.lock` hoặc `requirements.txt`:
- Giữ lại đầy đủ các gói `[ocr]` + `[demo]` (`v0.3.0`) trong `[project.dependencies]` của `pyproject.toml` trên nhánh `deploy/streamlit-cloud`:
  ```toml
  "rapidocr-onnxruntime>=1.3.0",
  "streamlit>=1.50.0",
  "plotly>=5.22.0",
  "pillow>=10.0.0",
  "python-docx>=1.1.0",
  "openpyxl>=3.1.0",
  "pypdfium2>=4.30.0",
  ```
- **Không** xóa các nhóm `[project.optional-dependencies]` (`dev`, `ocr`, `demo`).

Sau khi giải quyết conflict (hoặc khi `pyproject.toml` thay đổi):

```bash
# 3. Cập nhật uv.lock (KHÔNG dùng --upgrade để tránh nâng cấp ngoài ý muốn)
uv lock

# 4. Export lại requirements.txt từ uv.lock cho môi trường deploy
uv export --no-hashes --no-emit-project --no-dev -o requirements.txt

# 5. Kiểm tra thay đổi; chỉ commit nếu có conflict hoặc uv.lock/requirements.txt thay đổi, rồi push
git status --short
git diff --stat
# Nếu có thay đổi ở pyproject.toml / uv.lock / requirements.txt:
#   git add pyproject.toml uv.lock requirements.txt
#   git commit -m "chore(deploy): sync main into deploy/streamlit-cloud"
git push origin deploy/streamlit-cloud
```

Streamlit Community Cloud theo dõi nhánh `deploy/streamlit-cloud` và sẽ tự động build/redeploy khi có commit mới được push.

---

## 3. Vai trò các Tệp Cấu hình Triển khai

| Tệp | Nội dung / Mục đích |
|---|---|
| `packages.txt` | Cài các thư viện hệ thống `libgl1` và `libglib2.0-0` qua `apt` để `opencv-python` (kéo theo bởi `rapidocr-onnxruntime`) chạy được trên container Linux headless. |
| `.streamlit/config.toml` | Đặt `[server] headless = true` và `[browser] gatherUsageStats = false` cho runtime server không có trình duyệt. |
| `requirements-cloud.txt` | Bản export đầy đủ (`core + [ocr] + [demo]`) từ `uv.lock` lưu trên `main` để tham khảo/tái lập môi trường Cloud mà không làm phình `requirements.txt` lõi của `main`. |
| `app/main.py` | Entrypoint của Streamlit Community Cloud (`v0.3.0`); tự động thêm thư mục gốc và `src/` vào `sys.path` rồi render 4 tab (**Document Studio & X-Ray**, **Burst Document Lab**, **Benchmark & Ablation Viewer**, **Batch & Multi-Page PDF**); tự động sinh ảnh mẫu qua `app/utils.py` khi `data/raw/` hoặc `data/raw/documents/` trống. |

---

## 4. Lưu ý Quan trọng trên Streamlit Community Cloud

### Tại sao `pyproject.toml` + `uv.lock` được ưu tiên hơn `requirements.txt`?
- Streamlit Community Cloud phát hiện và ưu tiên cài đặt theo `pyproject.toml` + `uv.lock` bằng `uv` thay vì chỉ đọc `requirements.txt`.
- Nếu `pyproject.toml` chỉ chứa core dependencies mà bỏ `[ocr]` / `[demo]` ở optional extras, môi trường Cloud sẽ **không cài** `streamlit`, `plotly`, `pillow`, `python-docx`, `openpyxl`, `pypdfium2`, và `rapidocr-onnxruntime` dù `requirements.txt` có liệt kê chúng.
- Đó là lý do nhánh `deploy/streamlit-cloud` phải khai báo trực tiếp `[ocr]` và `[demo]` trong `[project.dependencies]` của `pyproject.toml` và cập nhật lại `uv.lock` + `requirements.txt`.

### Tại sao phải chọn Python `3.12` (không chọn `3.14`)?
- Trong **Advanced Settings** khi tạo/cấu hình app trên Streamlit Community Cloud, chọn **Python `3.12`**.
- CI của repository kiểm thử trên Python `3.10`, `3.11`, `3.12` (`.github/workflows/ci.yml`). Python `3.14` chưa có sẵn wheel tương thích cho đầy đủ các gói native/ML trong chuỗi `[ocr]` và khoa học ảnh (`onnxruntime`, `opencv-python`, `numpy`, `scipy`, `scikit-image`), dễ gây lỗi build hoặc treo khi cài đặt.

---

## 5. Checklist Release (`vX.Y.Z`)

1. Tạo nhánh release từ `main` (ví dụ `git checkout -b release/vX.Y.Z`).
2. Cập nhật `version = "X.Y.Z"` trong `pyproject.toml` và `__version__ = "X.Y.Z"` trong `src/noise_filter_cv/__init__.py` (cùng `CHANGELOG.md` / `README.md` nếu cần).
3. Chạy `uv lock` (không `--upgrade`) để đồng bộ version trong `uv.lock`, sau đó export lại `requirements.txt`, `requirements-dev.txt`, và `requirements-cloud.txt` (`uv export --no-hashes --no-emit-project --no-dev --extra ocr --extra demo -o requirements-cloud.txt`).
4. Chạy **Local CI Parity** đầy đủ trong `.venv/`:
   ```bash
   uv lock --check
   uv export --no-hashes --no-emit-project --no-dev -o requirements.txt
   uv export --no-hashes --no-emit-project --extra dev -o requirements-dev.txt
   uv export --no-hashes --no-emit-project --no-dev --extra ocr --extra demo -o requirements-cloud.txt
   git diff --exit-code requirements.txt requirements-dev.txt requirements-cloud.txt
   uv run ruff check src/ tests/ app/
   uv run pytest -v --cov=noise_filter_cv --cov-report=term-missing --cov-fail-under=85
   uv run python -m noise_filter_cv.pipeline --help
   ```
5. Review & merge nhánh release vào `main` (`--no-ff`), sau đó xóa nhánh `release/vX.Y.Z` đã merge.
6. Tạo **annotated tag** trên `main`:
   ```bash
   git checkout main
   git tag -a vX.Y.Z -m "Release vX.Y.Z"
   ```
7. Push `main` và tag:
   ```bash
   git push origin main --follow-tags
   ```
8. Đồng bộ `main` → `deploy/streamlit-cloud` theo mục 2 và push `deploy/streamlit-cloud`.
9. Kiểm tra trực tiếp ứng dụng live tại `https://ocr-filter-studio.streamlit.app/` (`v0.3.0`): mở đủ 4 tab (**Document Studio & X-Ray**, **Burst Document Lab**, **Benchmark & Ablation Viewer**, **Batch & Multi-Page PDF**), chạy thử ảnh mẫu / batch PDF và xác nhận OCR/X-Ray/Loupe/Split hoạt động không lỗi.

---

## 6. Lệnh Chạy Cục bộ (`uv` & Docker)

### Dùng `uv` (khuyến nghị)
```bash
# Cài core + dev + ocr + demo theo đúng uv.lock
uv sync --locked --extra dev --extra ocr --extra demo

# Chạy ứng dụng X-Ray Studio tại http://localhost:8501
uv run streamlit run app/main.py
```

### Dùng Docker / Docker Compose
```bash
# Build & chạy test suite trong container
docker compose up --build app

# Chạy X-Ray Studio qua Docker (profile "demo", cổng 8501)
docker compose --profile demo up --build demo
```
