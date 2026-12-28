# PTIT HCM Final Report — LaTeX Workspace (`report/`)

Academic **English** LaTeX report for the **Image Processing** course at **PTIT Ho Chi Minh City Campus** (Faculty of Information Technology No. 2).

- **Registered Topic:** *Noise Classification and Adaptive Image Filter Selection* (*Phân loại nhiễu và lựa chọn bộ lọc ảnh*)
- **Supervisor:** M.Sc. Huỳnh Trung Trụ
- **Students:** Dư Hoàng Phi (`N23DCCI057`), Phạm Minh Khang (`N23DCCAT034`) — Class `E23CQCNTT01-N`
- **GitHub:** https://github.com/duhoangphi2602/adaptive-noise-filter-cv
- **Live Demo:** https://ocr-filter-studio.streamlit.app/

## Directory Layout
```text
report/
├── main.tex                  # Master document (open & press Ctrl+Alt+B)
├── preamble.tex              # Fonts, margins, float tuning, PTIT palette, metadata
├── references.bib            # Course lecture notes + academic references (BibTeX)
├── assets/
│   └── ptit_logo.png         # Official PTIT logo (4251x4251 PNG)
├── chapters/
│   ├── 00_titlepage.tex      # PTIT HCM English cover page
│   ├── 00_frontmatter.tex    # Declaration, Acknowledgments, Abstract, Team Allocation, Abbreviations, TOC/LOF/LOT
│   ├── 01_introduction.tex   # Problem statement, objectives, deliverables
│   ├── 02_background.tex     # Lecture mapping (Ch. 2–14) & math formulations
│   ├── 03_architecture.tex   # TikZ flowchart, modules, API, 4-tab X-Ray Studio
│   ├── 04_experiments.tex    # Ablation, stress test, Burst, EN/VI OCR & discussion
│   └── 05_conclusion.tex     # Achievements, limitations & future work
└── build/                    # PDF & auxiliary build outputs (.gitignored)
```

## Build PDF
- **VS Code (LaTeX Workshop):** open `report/main.tex` → **`Ctrl + Alt + B`** (or **`Ctrl + S`** auto-build) → **`Ctrl + Alt + V`** to preview `report/build/main.pdf`.
- **CLI (Linux / macOS / Windows):**
  ```bash
  cd report && mkdir -p build
  lualatex -interaction=nonstopmode -output-directory=build main.tex
  BIBINPUTS=.: bibtex build/main
  lualatex -interaction=nonstopmode -output-directory=build main.tex
  lualatex -interaction=nonstopmode -output-directory=build main.tex
  ```
