# Tab 4 — `Batch & Multi-Page PDF`: Hướng dẫn trực quan Step-by-Step, Kịch bản Demo & Use Cases

Tài liệu hướng dẫn trình diễn **Tab 4 (`Batch & Multi-Page PDF`)** của ứng dụng **Document Denoising & X-Ray Studio** (`app/tabs/batch_studio.py`).

- **Live Demo:** https://ocr-filter-studio.streamlit.app/ *(bấm mục `Batch & Multi-Page PDF` trên Top Navigation Header)*
- **Chạy cục bộ:** `uv run streamlit run app/main.py`
- **Bản Word đầy đủ ảnh (để in / nộp báo cáo):** [`tab4-batch-multipage-pdf.docx`](tab4-batch-multipage-pdf.docx)
- **Tài liệu liên quan:** [`docs/demo-guides/README.md`](README.md) · [`tab1-document-studio-xray.md`](tab1-document-studio-xray.md) · [`tab2-burst-document-lab.md`](tab2-burst-document-lab.md) · [`tab3-benchmark-ablation-viewer.md`](tab3-benchmark-ablation-viewer.md) · [`docs/demo-spec.md`](../demo-spec.md)

---

## 1. Mục tiêu & Đối tượng sử dụng của Tab 4

Tab 4 biến pipeline thích nghi từ công cụ xử lý từng ảnh lẻ thành **trạm số hóa hàng loạt (batch production)** cho cả tài liệu ảnh scan rời và PDF nhiều trang:

1. **Nạp lô hỗn hợp linh hoạt:** Nhận đồng thời nhiều ảnh (`PNG`, `JPG`, `JPEG`, `BMP`, `WEBP`, `TIFF`) và PDF nhiều trang (tối đa **50 trang/PDF**, raster hóa ở `150` / `200` / `300 DPI` qua `pypdfium2`).
2. **Thích nghi riêng cho từng trang:** Mỗi trang trong lô được tự động ước lượng bóng đổ (`M2`), phân loại nhiễu, chọn bộ lọc tối ưu riêng (`bilateral` cho nhiễu vừa vs `nlm` cho nhiễu nặng/tối góc) cùng các tùy chọn opt-in `Perspective`, `Deskew`, `CLAHE Mode` (`auto` / `off` / `on`).
3. **Batch OCR đa ngôn ngữ (`ch_v4` vs `vi_v6`):** Hỗ trợ nhận dạng văn bản song song từng trang, hiển thị `Mean OCR Conf` và đối chứng trực tiếp độ chính xác dấu thanh tiếng Việt giữa `PP-OCRv4 ch` và `PP-OCRv6 vi`.
4. **Xuất bản tức thì & an toàn dữ liệu:** Ghép toàn bộ trang đã phục hồi thành **`batch_restored.pdf`** (`%PDF-1.4`) hoặc đóng gói **`batch_restored.zip`** (gồm `images/*.png`, `ocr/*.txt`, `ocr/*.md`, `ocr/combined_ocr.txt` và `manifest.json`). Tích hợp **Signature Guard** tự xóa kết quả cũ khi đổi file/tùy chọn và bắt lỗi PDF hỏng êm ái không văng traceback.

---

## 2. Hướng dẫn cầm tay chỉ việc từng bước (8 ảnh Infographic tiếng Việt chi tiết)

Mỗi ảnh đều có **thanh tiêu đề `#0F172A`**, **khung/oval/mũi tên đỏ `#FF1E1E` đánh số**, và **bảng chú thích 2 cột tiếng Việt ngay dưới ảnh** giải thích **(a) Tên thành phần**, **(b) Chức năng là gì**, và **(c) Khi thay đổi / bấm thì kết quả ra sao**.

### Step 1 — Tổng quan Tab 4 & Trạng thái rỗng (`①` → `⑧`)
- **`①` Top Nav `Batch & Multi-Page PDF`:** Chuyển sang Tab 4 từ bất kỳ tab nào (giữ nguyên trạng thái Tab 1–3).
- **`②` `Upload Images & Multi-Page PDFs`:** Chọn nhiều ảnh scan và/hoặc PDF (tối đa 50 trang/PDF).
- **`③` `PDF Render DPI` (`150` / `200` / `300`):** Độ phân giải raster hóa mỗi trang PDF (mặc định `200 DPI`).
- **`④` `Perspective` & `Deskew` (Opt-in):** Nắn góc 4 điểm và xoay thẳng nghiêng ±15° (mặc định tắt cả hai).
- **`⑤` `Illumination Norm (M2)` & `CLAHE Mode`:** Cân bằng sáng bóng đổ từng trang; `CLAHE Mode` gồm `Auto`, `Off`, `Always On`.
- **`⑥` `Run Batch OCR` & `OCR Model Profile`:** Bật trích xuất văn bản và chọn `ch_v4` (EN/ZH) hoặc `vi_v6` (tiếng Việt có dấu).
- **`⑦` Nút `Process Batch`:** Khóa an toàn khi chưa có file nào được tải lên.
- **`⑧` Banner hướng dẫn trạng thái rỗng:** Nhắc tải file bên trái và bấm `Process Batch`.

![Step 1: Tổng quan Tab 4 và trạng thái rỗng](images/tab4/step01-overview-empty-state.png)

---

### Step 2 — Tải lô hỗn hợp (PDF 2 trang EN + ảnh hóa đơn VI) & Sẵn sàng (`①` → `⑦`)
- **`①` Danh sách 2 file đã nạp:** `sample_multipage_2p.pdf` (`498.0 KB`, 2 trang EN) + `03_doc_vi_low_light_shadow.png` (`1.2 MB`, 1 trang VI) → tổng cộng **3 trang xử lý**.
- **`②` `Deskew = ON`:** Tự động ước lượng và xoay thẳng góc nghiêng ±15° sau lọc nhiễu hạt.
- **`③` `Illumination Norm (M2) = ON`:** Tự phát hiện bóng đổ đèn bàn hoặc nền tối từng trang.
- **`④` `Run Batch OCR = ON`:** Trích xuất văn bản từng trang và đóng gói kèm trong Batch ZIP.
- **`⑤` `OCR Model Profile = ch_v4`:** Dùng profile mặc định `PP-OCRv4 ch` làm mốc đối chứng với `vi_v6` ở Step 6.
- **`⑥` Nút `Process Batch` (đã mở khóa):** Sáng đỏ ngay khi có ít nhất 1 file hợp lệ.
- **`⑦` Banner `Ready to process 2 file(s). Click Process Batch on the left.`:** Không chạy tác vụ nặng trước khi người dùng nhấn xác nhận.

![Step 2: Tải lô hỗn hợp và trạng thái sẵn sàng](images/tab4/step02-mixed-upload-ready.png)

---

### Step 3 — Kết quả xử lý lô: 3 KPI, Bảng tóm tắt & Xuất PDF/ZIP (`①` → `⑤`)
- **`①` 3 thẻ KPI tổng quan lô:** **`Pages Processed = 3`** | **`Total Latency = 1471.4 ms`** | **`Mean OCR Conf = 0.831`** (`ch_v4`).
- **`②` Bảng tóm tắt chi tiết từng trang (`Summary Table`):**
  - `sample_multipage_2p.pdf — Page 1`: `gaussian` | `bilateral -> illumination_normalize -> sharpen_unsharp_mask` (`410.9 ms`).
  - `sample_multipage_2p.pdf — Page 2`: `gaussian` | `bilateral -> sharpen_unsharp_mask`.
  - `03_doc_vi_low_light_shadow.png`: `gaussian` | `nlm -> illumination_normalize -> sharpen_unsharp_mask` (`663.6 ms`).
- **`③` `Download Multi-Page PDF`:** Ghép 3 trang đã phục hồi thành **`batch_restored.pdf`** (`830,083 B`, chuẩn `%PDF-1.4`).
- **`④` `Download Batch ZIP (PNGs + OCR TXT/MD)`:** Đóng gói **`batch_restored.zip`** (`3,100,746 B`) gồm `images/*.png`, `ocr/*.txt`, `ocr/*.md`, `ocr/combined_ocr.txt` và `manifest.json`.
- **`⑤` Cấu hình OCR đang áp dụng:** `Run Batch OCR = ON` + `Default (PP-OCRv4 ch — EN/ZH)`.

![Step 3: Kết quả xử lý lô, bảng tóm tắt và thanh xuất PDF/ZIP](images/tab4/step03-results-kpis-table-exports.png)

---

### Step 4 — Xem trước Trang 1 (`sample_multipage_2p.pdf — Page 1`, `①` → `⑤`)
- **`①` Dropdown `Page Preview`:** Đang chọn `1. sample_multipage_2p.pdf — Page 1`.
- **`②` Dòng thông số trang 1:** `Noises: gaussian | Filters: bilateral -> illumination_normalize -> sharpen_unsharp_mask | Latency: 410.9 ms`.
- **`③` `Before (Input Page)`:** Trang PDF raster ở 200 DPI với nền bóng đổ loang và nhiễu hạt Gaussian dày.
- **`④` `After (Restored Page)`:** Nền giấy trắng đều sau `M2`, chữ sắc nét hơn hẳn nhờ `bilateral` và `sharpen_unsharp_mask`.
- **`⑤` `Recognized Page OCR Text` (`ch_v4`):** Khung mã hiển thị văn bản trích xuất của trang 1 (kèm nút copy góc phải).

![Step 4: Xem trước trang 1 tiếng Anh có bóng đổ](images/tab4/step04-preview-page1-en-shadow.png)

---

### Step 5 — Xem trước Trang 3 tiếng Việt với `ch_v4` (Mốc đối chứng rơi dấu, `①` → `⑤`)
- **`①` `Page Preview = 3. 03_doc_vi_low_light_shadow.png`:** Xem xen kẽ ảnh đơn tải kèm với file PDF trong cùng một lô.
- **`②` Thông số trang 3:** `Noises: gaussian | Filters: nlm -> illumination_normalize -> sharpen_unsharp_mask | Latency: 663.6 ms` *(pipeline tự nâng cấp từ `bilateral` lên `nlm` do nhiễu nặng hơn)*.
- **`③` `Before (Input Page)`:** Hóa đơn tiếng Việt chụp thiếu sáng với quầng sáng trắng giữa trang và bóng tối dày quanh viền.
- **`④` `After (Restored Page)`:** `M2` làm phẳng hoàn toàn quầng sáng và bóng tối; chữ `HÓA ĐƠN BÁN LẺ` rõ nét từng dấu.
- **`⑤` OCR Text từ `ch_v4` (mất dấu):**
  - `"HOA DON BAN LE CONG HOA XA HOI CHU NGHIA VIETNAM Cura hang: Thiet bi Quang hoc Minh Khang San pham: Bo loc ánh sang so luong 2 Tong tien:125.000d"`

![Step 5: Trang 3 tiếng Việt với profile ch_v4 bị mất dấu](images/tab4/step05-preview-page3-vi-chv4.png)

---

### Step 6 — Chuyển sang `vi_v6` (`PP-OCRv6 vi`): Khôi phục trọn vẹn dấu tiếng Việt (`①` → `④`)
- **`①` `OCR Model Profile = vi_v6`:** Chuyển sang `Vietnamese Diacritics (PP-OCRv6 vi)` rồi bấm `Process Batch` chạy lại.
- **`②` `Page Preview = Trang 3 (VI)`:** Mở lại đúng `03_doc_vi_low_light_shadow.png` để so sánh 1-1 với Step 5.
- **`③` `After (Restored Page)`:** Ảnh đầu ra giữ nguyên chất lượng sạch bóng đổ nhờ `@st.cache_data` trong `app/state.py` (`Mean OCR Conf = 0.831` cho cả `ch_v4` `0.8310` lẫn `vi_v6` `0.8314`, nhưng phân bố theo trang khác nhau).
- **`④` OCR Text từ `vi_v6` (đủ dấu thanh & `đ`):**
  - `"HÓA ĐƠNBÁN LẺ CỘNG HÒA XÃ HỘI CHỦ NGHĨA VIỆTNAM Cửa hàng:Thiết bị Quang học Minh Khang Sản phẩm: Bộ lọc ánh sáng số lượng 2 Tổng tiền:125.000đ"`
  - *Lưu ý thực nghiệm:* Trên trang 3 tiếng Việt, `ch_v4` đạt confidence thô cao hơn (`0.9323` vs `0.9126`) nhưng **mất hầu hết dấu thanh**; điều này cho thấy không thể chỉ nhìn `OCR Conf` để đánh giá chất lượng tiếng Việt.

![Step 6: Trang 3 tiếng Việt với profile vi_v6 đủ dấu](images/tab4/step06-preview-page3-vi-viv6.png)

---

### Step 7 — Cơ chế chống hiển thị kết quả cũ (`Signature Guard`, `①` → `③`)
- **`①` Vừa đổi `OCR Model Profile`:** Chuyển từ `ch_v4` sang `vi_v6` (bất kỳ thay đổi nào ở file, `DPI`, `Perspective`, `Deskew`, `M2`, `CLAHE`, `OCR` đều kích hoạt guard).
- **`②` Nút `Process Batch` sẵn sàng:** Yêu cầu bấm chạy lại để đảm bảo bảng và file xuất khớp 100% với tùy chọn mới.
- **`③` Banner `Signature Guard`:** `Uploaded files or batch options changed. Click Process Batch to run.` — tự động xóa `batch_studio_results` cũ khỏi `session_state`.

![Step 7: Cơ chế Signature Guard khi thay đổi tùy chọn](images/tab4/step07-options-changed-stale-guard.png)

---

### Step 8 — Edge Case: Tải lên file PDF hỏng (`corrupt_doc.pdf`, `①` → `④`)
- **`①` File `corrupt_doc.pdf` (`61.0 B`):** File PDF cố tình hỏng nội dung nhị phân để kiểm thử khả năng bắt lỗi của `PDFium`.
- **`②` Bấm `Process Batch`:** Hệ thống tiếp nhận bình thường, không treo spinner và không văng traceback.
- **`③` Warning banner (chi tiết lỗi):** `Failed to load PDF 'corrupt_doc.pdf': Could not render PDF document: Failed to load document (PDFium: Data format error).`
- **`④` Error banner (dừng an toàn):** `No valid document pages could be loaded from the uploaded files.` — không hiển thị bảng rỗng hay nút tải PDF/ZIP hỏng.

![Step 8: Edge case tải file PDF hỏng định dạng](images/tab4/step08-corrupt-pdf-edge-case.png)

---

## 3. Các Use Cases thực tế (`UC-1` → `UC-5`) & Danh mục điều khiển

| Use Case | Cấu hình / Kịch bản | Kết quả thực nghiệm đã kiểm chứng |
|---|---|---|
| **UC-1: Khởi tạo & kiểm tra rỗng** | Mở Tab 4 khi chưa tải file | Nút `Process Batch` bị khóa, banner hướng dẫn rõ ràng |
| **UC-2: Số hóa lô hỗn hợp PDF + ảnh** | `sample_multipage_2p.pdf` (2 trang) + `03_doc_vi_low_light_shadow.png`, `200 DPI`, `Deskew=ON`, `M2=ON`, `OCR=ON (ch_v4)` | **`3` trang**, **`1471.4 ms`**, **`Mean OCR Conf = 0.831`**, xuất đủ `batch_restored.pdf` và `batch_restored.zip` |
| **UC-3: So sánh `ch_v4` vs `vi_v6` tiếng Việt** | Trang 3 (`03_doc_vi_low_light_shadow.png`), đổi `OCR Model Profile` sang `vi_v6` | `ch_v4` (conf `0.9323`, mean `0.8310`): `HOA DON BAN LE ... Cura hang ... 125.000d` → `vi_v6` (conf `0.9126`, mean `0.8314`): **`HÓA ĐƠNBÁN LẺ ... Cửa hàng ... 125.000đ`** |
| **UC-4: Chống tải nhầm cấu hình cũ** | Đổi bất kỳ tùy chọn hoặc danh sách file sau khi đã chạy | Tự xóa kết quả cũ và hiện banner `Signature Guard` |
| **UC-5: An toàn trước PDF hỏng** | Tải `corrupt_doc.pdf` (`61.0 B`) rồi bấm `Process Batch` | Warning nêu rõ `PDFium: Data format error` + Error banner dừng sạch, không traceback |

### Danh mục đầy đủ điều khiển trên Tab 4

| Điều khiển | Loại | Giá trị / Mặc định | Tác động thực tế |
|---|---|---|---|
| `Upload Images & Multi-Page PDFs` | File uploader (multi) | `png, jpg, jpeg, bmp, webp, tif, tiff, pdf` | Nạp nhiều ảnh + PDF (tối đa **50 trang/PDF**) |
| `PDF Render DPI` | Selectbox | `150`, **`200`**, `300` | Độ phân giải raster hóa từng trang PDF |
| `Perspective` | Toggle | `False` | Nắn góc 4 điểm từng trang nếu phát hiện viền tài liệu |
| `Deskew` | Toggle | `False` | Ước lượng & xoay thẳng nghiêng `±15°` |
| `Illumination Norm (M2)` | Toggle | `True` | Tự động phẳng bóng đổ/nền tối theo từng trang |
| `CLAHE Mode` | Selectbox | **`auto`**, `off`, `on` | Tự tăng tương phản cục bộ khi chữ mờ/tối |
| `Run Batch OCR` | Toggle | `False` *(khóa nếu thiếu OCR)* | Trích xuất text từng trang & nhúng `ocr/*.txt`, `ocr/*.md`, `ocr/combined_ocr.txt` |
| `OCR Model Profile` | Selectbox | **`ch_v4`**, `vi_v6` | Chọn engine `PP-OCRv4 ch` (EN/ZH) hoặc `PP-OCRv6 vi` (tiếng Việt) |
| `Process Batch` | Primary button | Khóa khi rỗng | Chạy toàn bộ lô, dựng bảng, preview & tạo `PDF`/`ZIP` |
| `Download Multi-Page PDF` | Download button | `batch_restored.pdf` | Ghép tất cả trang đã lọc thành 1 file PDF |
| `Download Batch ZIP` | Download button | `batch_restored.zip` | Xuất `images/*.png`, `ocr/*.txt`, `ocr/*.md`, `ocr/combined_ocr.txt` và `manifest.json` |
| `Page Preview` | Selectbox | Trang 1 … N | Xem đối chiếu `Before`/`After` và `Recognized Page OCR Text` |

---

## 4. Kịch bản thuyết trình trực tiếp (3 phút & 5 phút)

### Kịch bản 3 phút (Nhanh & Đắt giá)
1. **0:00–0:40 (Step 1–2):** Giới thiệu Tab 4 như bản triển khai hàng loạt thực tế; tải lên cùng lúc **PDF 2 trang EN + ảnh hóa đơn VI**, bật `Deskew` + `Run Batch OCR` (`ch_v4`).
2. **0:40–1:40 (Step 3–4):** Bấm `Process Batch` → chỉ vào **3 KPI** (`3 pages`, `1471.4 ms`, `0.831`), bảng tóm tắt cho thấy **mỗi trang tự chọn bộ lọc khác nhau** (`bilateral` vs `nlm`), và 2 nút tải `PDF`/`ZIP`.
3. **1:40–2:30 (Step 5–6):** Chọn Trang 3 (`03_doc_vi_low_light_shadow.png`) → chỉ rõ `ch_v4` mất dấu (`HOA DON BAN LE`), đổi sang `vi_v6`, chạy lại → chữ lên đủ **`HÓA ĐƠNBÁN LẺ ... Cửa hàng ... 125.000đ`**.
4. **2:30–3:00 (Step 8):** Chốt nhanh khả năng bắt lỗi PDF hỏng (`corrupt_doc.pdf`) sạch sẽ không crash.

### Kịch bản 5 phút (Đầy đủ cho hội đồng bảo vệ)
- **Phút 1:** Step 1 (kiến trúc batch, giới hạn 50 trang/PDF, `PDF Render DPI`).
- **Phút 2:** Step 2–3 (tải lô hỗn hợp, chạy `ch_v4`, giải thích `Signature` & từng cột bảng `Detected Noises`, `Applied Filters`, `Deskew (°)`).
- **Phút 3:** Step 4–5 (xem trước Before/After trang 1 EN bóng đổ và trang 3 VI tối góc; chỉ ra vì sao M2 + NLM xử lý nền tối sạch sẽ).
- **Phút 4:** Step 6–7 (trình diễn `Signature Guard` khi đổi profile sang `vi_v6`, chạy lại đối chứng dấu thanh tiếng Việt).
- **Phút 5:** Step 8 (demo `corrupt_doc.pdf`, nhấn mạnh cơ chế bỏ qua file lỗi khi chạy kèm file hợp lệ và mở `batch_restored.zip` cho giảng viên xem `ocr/combined_ocr.txt` cùng `manifest.json`).

---

## 5. Q&A phản biện thường gặp từ giảng viên

1. **Hỏi:** *Nếu tải file PDF có 200 trang thì hệ thống xử lý thế nào?*
   **Đáp:** Tab 4 giới hạn an toàn **`_MAX_PAGES_PER_PDF = 50`** trang/PDF để tránh tràn RAM/CPU trên bản Streamlit Cloud miễn phí, đồng thời hiển thị thanh tiến trình trực tiếp `Processed idx / total_pages pages...`.
2. **Hỏi:** *Vì sao ở Step 3, Trang 1 dùng `bilateral` còn Trang 3 lại dùng `nlm`?*
   **Đáp:** Mỗi trang được bộ phân loại `noise_filter_cv` đánh giá độc lập dựa trên mức nhiễu Gaussian ước lượng (`σ`). Trang 3 tối và nhiễu nặng hơn nên tự động chuyển sang `nlm` để khử nhiễu mà vẫn giữ nét dấu tiếng Việt.
3. **Hỏi:** *Vì sao đổi từ `ch_v4` sang `vi_v6` mà `Total Latency` vẫn là `1471.4 ms`?*
   **Đáp:** Hàm lọc ảnh `run_pipeline_with_ui_settings` được cache theo chữ ký ảnh + cấu hình lọc trong Streamlit, nên khi chỉ đổi model OCR, bước lọc ảnh được tái sử dụng tức thì và không tốn thời gian chạy lại.
4. **Hỏi:** *Nếu một lô có 1 file PDF hỏng và 2 ảnh hợp lệ thì cả lô có bị hủy không?*
   **Đáp:** Không. Lớp `load_uploaded_document_pages` sẽ ghi nhận cảnh báo vàng cho file PDF hỏng (`PDFium: Data format error`) và **vẫn tiếp tục xử lý, xuất PDF/ZIP cho toàn bộ các trang hợp lệ**. Chỉ khi không còn trang nào hợp lệ mới hiển thị lỗi đỏ dừng lại (như minh họa ở Step 8).
