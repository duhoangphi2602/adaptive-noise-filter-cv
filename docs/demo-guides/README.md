# Kịch bản Demo & Use Cases theo từng Tab (`docs/demo-guides/`)

Thư mục này chứa tài liệu **hướng dẫn demo trực tiếp, danh mục tương tác và kịch bản thuyết trình** cho từng trang (tab) của ứng dụng **Document Denoising & X-Ray Studio** (`app/main.py`).

- **Bản demo trực tuyến (Production):** https://ocr-filter-studio.streamlit.app/ *(triển khai từ nhánh `deploy/streamlit-cloud`)*
- **Khởi chạy cục bộ:**
  ```bash
  uv sync --locked --extra ocr --extra demo
  uv run streamlit run app/main.py
  ```

---

## Mục lục theo 4 Tab (Top Navigation Header)

| Tab | Tên trang trên Header | File hướng dẫn | Trạng thái |
|---:|---|---|---|
| **1** | `Document Studio & X-Ray` | [`tab1-document-studio-xray.md`](tab1-document-studio-xray.md) · [`tab1-document-studio-xray.docx`](tab1-document-studio-xray.docx) | **Sẵn sàng** (**10 ảnh infographic** chú thích tiếng Việt chi tiết từng nút/tác động, gồm mở bung 7-step Overrides `3C` & đối chứng `ch_v4` vs `vi_v6` `7B`, bản Word `.docx`) |
| **2** | `Burst Document Lab` | [`tab2-burst-document-lab.md`](tab2-burst-document-lab.md) · [`tab2-burst-document-lab.docx`](tab2-burst-document-lab.docx) | **Sẵn sàng** (**7 ảnh infographic** chú thích tiếng Việt chi tiết từng nút/tác động, 5 Frames / 7 Frames / Fallback `<3`, Loupe 4x, OCR giảm nửa CER/WER, bản Word `.docx`) |
| **3** | `Benchmark & Ablation Viewer` | [`tab3-benchmark-ablation-viewer.md`](tab3-benchmark-ablation-viewer.md) · [`tab3-benchmark-ablation-viewer.docx`](tab3-benchmark-ablation-viewer.docx) | **Sẵn sàng** (**8 ảnh infographic** chú thích tiếng Việt chi tiết từng nút/tác động, All Scenarios/Burst/Shadow filters, EN vs VI breakdown, Live Quick Benchmark, 2 edge cases null OCR & JSON lỗi, bản Word `.docx`) |
| **4** | `Batch & Multi-Page PDF` | [`tab4-batch-multipage-pdf.md`](tab4-batch-multipage-pdf.md) · [`tab4-batch-multipage-pdf.docx`](tab4-batch-multipage-pdf.docx) | **Sẵn sàng** (**8 ảnh infographic** chú thích tiếng Việt chi tiết từng nút/tác động, lô hỗn hợp PDF 2 trang + ảnh VI, đối chứng `ch_v4` vs `vi_v6`, Signature Guard, edge case PDF hỏng, bản Word `.docx`) |

---

## Quy ước chung cho các file trong thư mục

1. **Số liệu thực nghiệm thật:** Mọi chỉ số (`PSNR`, `SSIM`, `σ`, `Latency`, `CER`, `WER`, `Conf`, `sp_mask` pixels) trong tài liệu đều trích từ kết quả chạy thật trên repo/app — không giả lập hoặc ước chừng.
2. **Cấu trúc đồng nhất:** Mỗi file `tab<N>-*.md` gồm 5 phần:
   - **Phần 1:** Mục tiêu & Đối tượng sử dụng
   - **Phần 2:** Các Use Cases thực tế (UC-1 … UC-N)
   - **Phần 3:** Danh mục đầy đủ mọi nút bấm, slider, toggle, dropdown → kết quả thực tế
   - **Phần 4:** Kịch bản thuyết trình trực tiếp có bấm giờ (3 phút & 5 phút)
   - **Phần 5:** Q&A phản biện thường gặp từ giảng viên
3. **Liên kết chéo:** Đối chiếu thêm kiến trúc lõi tại [`../architecture.md`](../architecture.md), hợp đồng API tại [`../spec.md`](../spec.md), và đặc tả UI tại [`../demo-spec.md`](../demo-spec.md).
