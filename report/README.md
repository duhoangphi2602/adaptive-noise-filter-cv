# Thư mục Báo cáo Đồ án LaTeX (Chuẩn PTIT)

Cấu trúc gọn sạch để soạn báo cáo đồ án môn học **Xử lý ảnh số** bằng **LaTeX Workshop (VS Code)** với **TeX Live (Linux/macOS)** hoặc **MiKTeX (Windows)**.

## 1. Cấu trúc thư mục

```text
report/
├── main.tex                  # File gốc (mở file này và nhấn Ctrl + Alt + B)
├── preamble.tex              # Font tiếng Việt, lề A4, màu PTIT, header/footer
├── references.bib            # Tài liệu tham khảo BibTeX
├── assets/
│   └── ptit_logo.png         # Logo chính thức Học viện PTIT (4251×4251 PNG)
├── chapters/
│   ├── 00_titlepage.tex      # Trang bìa khung đôi chuẩn PTIT có logo
│   ├── 00_frontmatter.tex    # Cam đoan, Cảm ơn, Tóm tắt, Từ viết tắt, Mục lục
│   ├── 01_introduction.tex   # Chương 1: Giới thiệu đề tài
│   ├── 02_background.tex     # Chương 2: Cơ sở lý thuyết & ánh xạ bài giảng
│   ├── 03_architecture.tex   # Chương 3: Kiến trúc hệ thống & X-Ray Studio
│   ├── 04_experiments.tex    # Chương 4: Thực nghiệm, Benchmark & Ablation
│   └── 05_conclusion.tex     # Chương 5: Kết luận & Hướng phát triển
└── build/                    # Thư mục xuất PDF & file tạm (đã .gitignore)
```

## 2. Cách biên dịch PDF

### Cách 1: Trong VS Code / LaTeX Workshop (Khuyến nghị)
- Cấu hình sẵn tại [`.vscode/settings.json`](../.vscode/settings.json) dùng **`lualatex -> bibtex -> lualatex x2`** (hỗ trợ đầy đủ dấu tiếng Việt qua `fontspec` + `Liberation Serif`, không cần cài `vietnam.ldf`).
- Mở `report/main.tex` → nhấn **`Ctrl + Alt + B`** để build (hoặc chỉ cần **`Ctrl + S`** vì đã bật `autoBuild: onSave`).
- Nhấn **`Ctrl + Alt + V`** để xem file PDF `report/build/main.pdf` ngay trong tab VS Code.

### Cách 2: Dòng lệnh (Linux / macOS / Windows)
```bash
cd report
mkdir -p build
lualatex -interaction=nonstopmode -output-directory=build main.tex
BIBINPUTS=.: bibtex build/main
lualatex -interaction=nonstopmode -output-directory=build main.tex
lualatex -interaction=nonstopmode -output-directory=build main.tex
```

## 3. Chèn nhanh ảnh có sẵn của dự án
`preamble.tex` đã khai báo sẵn:
```latex
\graphicspath{{assets/}{../docs/demo-guides/images/}}
```
Vì vậy bạn có thể chèn trực tiếp bất kỳ ảnh nào trong 33 ảnh Infographic đã có mà không cần copy lại:
```latex
\includegraphics[width=0.95\textwidth]{tab2/step03-3col-and-export.png}
```

## 4. Thông tin cần điền trước khi nộp
Mở `report/preamble.tex` và sửa các macro ở cuối file:
- `\reportStudent`
- `\reportStudentID`
- `\reportClass`
- `\reportInstructor`
