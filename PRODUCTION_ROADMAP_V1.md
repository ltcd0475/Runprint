# Runprint Hub — Production v1.0 Blueprint & 10 Killer Features Roadmap

> **Tài liệu Định hướng Kỹ thuật & Đặc tả Tính năng Toàn diện (Specification & Implementation Blueprint)**  
> **Dự án**: Runprint (QR — Quick Reproducibility Platform for Machine Learning)  
> **Phiên bản mục tiêu**: v1.0 Official Production Release  
> **Ngày lập**: 21-09-2026  
> **Trạng thái**: Hoàn thiện thiết kế & Sẵn sàng triển khai  

---

## 📌 Lời Mở Đầu & Tầm Nhìn Sản Phẩm

Runprint được thiết kế với triết lý: **Zero-Dependency, Siêu nhẹ, Độc lập, Tuyệt đối Tái lập (100% Reproducibility)**. Không cồng kềnh như MLflow, không đòi hỏi trả phí hay gửi dữ liệu lên cloud như Weights & Biases (WandB), Runprint mang lại trải nghiệm đỉnh cao cho các nhà nghiên cứu độc lập, phòng thí nghiệm AI, và các nhóm kỹ thuật ML/DL.

Tài liệu này đặc tả chi tiết **10 tính năng cốt lõi và đột phá** được chia làm 2 giai đoạn:
- **Pillar A (4 Tính năng Hoàn thiện Nền tảng)**: Chuẩn hóa tính năng bảng biểu, xuất gói tái lập độc lập, dọn dẹp dung lượng ổ đĩa, và bộ lọc ma trận tags.
- **Pillar B (6 Tính năng Đột phá Game-Changer)**: Những "vũ khí độc nhất vô nhị" đưa Runprint vượt lên trên các công cụ MLOps truyền thống.

---

```mermaid
mindmap
  root((Runprint v1.0 Roadmap))
    Pillar A: Core Foundation
      1. Runs Leaderboard Table
      2. Reproducibility Bundle ZIP
      3. Disk & Checkpoint Pruning
      4. Compound Tag Filters
    Pillar B: Game-Changer Innovations
      5. Code Time-Machine Fork
      6. Auto-Paper LaTeX Exporter
      7. Zero-Server Shareable HTML
      8. Parallel Coordinates Radar
      9. Hardware Bottleneck & Green AI
      10. Visual Artifacts Timeline Slider
```

---

## 🏛️ PHẦN I: PILLAR A — 4 TÍNH NĂNG HOÀN THIỆN NỀN TẢNG (CORE FOUNDATION)

### 1. Runs Leaderboard / Data Grid Table View (Bảng Tổng Hợp Thí Nghiệm Toàn Diện)

#### Bối cảnh & Nỗi đau
Hiện tại UI hoạt động theo mô hình *Master-Detail* (cột trái danh sách thẻ Card, cột phải chi tiết 1 run). Khi kỹ sư thực hiện Hyperparameter Sweep hoặc train từ 20 đến 100 runs, việc bấm từng card ở sidebar để so sánh metric là cực kỳ bất tiện.

#### Đặc tả Kỹ thuật
* **Giao diện**: Thêm nút chuyển đổi góc trên thanh điều hướng: `[ Master-Detail ]` $\leftrightarrow$ `[ Leaderboard View ]`.
* **Cấu trúc Bảng Dữ liệu (Grid Table)**:
  * **Cột cố định (Sticky)**: Run ID, Version Badge, Status.
  * **Cột thông tin**: Started At (ngày giờ), Entrypoint Script, Git Commit SHA (clean/dirty).
  * **Cột hiệu năng**: Duration (s), Restorability Score (/100).
  * **Cột Metrics động (Dynamic Metric Columns)**: Tự động trích xuất các metric chính (`best_val_loss`, `best_val_acc`, `latest_f1`, v.v.).
  * **Cột Tags**: Hiển thị dạng chip pill.
* **Tương tác**:
  * **Sort đa cột**: Click vào tiêu đề cột để sắp xếp Tăng/Giảm (ví dụ: tìm Run có `val_acc` cao nhất).
  * **Column Selector**: Cho phép ẩn/hiện cột tùy biến.
  * **Export to CSV / Excel**: 1-click xuất toàn bộ bảng số liệu ra file `runs_summary.csv` để đưa vào báo cáo.

---

### 2. Standalone Reproducibility Bundle ZIP (Gói Tái Lập Độc Lập 1-Click)

#### Bối cảnh & Nỗi đau
Một bài báo khoa học hoặc một dự án chuyển giao cho khách hàng cần một minh chứng tái lập có thể chạy độc lập. Người nhận không nhất thiết phải cài đặt trước Runprint hay biết cấu hình phức tạp.

#### Đặc tả Kỹ thuật
* **Nút bấm trên UI**: `Download Reproducibility Bundle (.zip)`.
* **Cấu trúc file ZIP sinh ra (`bundle_<run_id>.zip`)**:
  ```text
  bundle_QR-20260920-D776-v1/
  ├── code_snapshot/           # Toàn bộ mã nguồn tại thời điểm chạy (kèm uncommitted patch)
  ├── environment/
  │   ├── requirements.lock    # File lock 100% chính xác từng version package
  │   └── direct_packages.txt  # Danh sách package chính
  ├── metadata/
  │   ├── manifest.json        # Siêu dữ liệu toàn diện (OS, CPU, GPU, Seed, Timestamps)
  │   └── model_summary.json   # Cấu trúc model & số lượng tham số
  ├── logs/
  │   ├── stdout.log           # Log thực tế từng dòng
  │   └── metrics.jsonl        # Chuỗi số liệu metric
  ├── run_reproduce.bat        # Script 1-click chạy lại trên Windows
  └── run_reproduce.sh         # Script 1-click chạy lại trên Linux/macOS
  ```
* **Logic của `run_reproduce` script**:
  * Tự động tạo virtualenv cách ly: `python -m venv .repro_venv`.
  * Cài đặt đúng lockfile: `pip install -r environment/requirements.lock`.
  * Chạy lại câu lệnh gốc đã ghi trong manifest và so sánh output.

---

### 3. Artifacts & Checkpoint Storage Pruner (Dọn Dẹp Ổ Đĩa & Quản Lý Checkpoint)

#### Bối cảnh & Nỗi đau
Mỗi run ML thường lưu file trọng số mô hình (`.pt`, `.ckpt`, `.bin`) nặng từ vài trăm MB đến vài GB. Sau 50 lần train, thư mục dự án có thể ngốn từ 20GB - 100GB dung lượng ổ cứng, gây nghẽn máy.

#### Đặc tả Kỹ thuật
* **Chế độ dòng lệnh (CLI)**:
  ```bash
  # Xóa checkpoint của các run cũ/kém, chỉ giữ lại weights của 5 run tốt nhất theo val_loss:
  qr prune --keep-best 5 --metric val_loss

  # Xóa sạch checkpoint của các run thất bại hoặc bị ngắt quãng (failed/interrupted):
  qr prune --clean-failed

  # Xem trước dung lượng có thể giải phóng mà chưa xóa thật:
  qr prune --dry-run
  ```
* **Chế độ UI (Storage Health & Prune Modal)**:
  * Widget thống kê dung lượng ổ cứng: *"Runprint đang sử dụng 4.8 GB qua 68 runs"*.
  * **Soft Prune**: Xóa file checkpoint nặng, giữ lại file log, metrics, manifest để bảo toàn lịch sử nghiên cứu.
  * **Bulk Delete**: Chọn nhiều run bằng checkbox và xóa hàng loạt.

---

### 4. Hệ Thống Tìm Kiếm & Quản Lý Tags Nâng Cao (Compound Filters & Multi-Tag Matrix)

#### Bối cảnh & Nỗi đau
Khi số lượng run tăng lên, tìm kiếm đơn giản theo 1 từ khóa không đủ để đáp ứng nhu cầu truy vấn phức tạp của kỹ sư.

#### Đặc tả Kỹ thuật
* **Compound Search Syntax**: Hỗ trợ cú pháp tìm kiếm logic:
  * `status:completed tag:vision`
  * `script:train_eval_demo.py score>=90`
  * `lr<0.001 loss<=0.3`
* **Multi-Tag Matrix Dropdown**:
  * Cho phép chọn đồng thời nhiều tags bằng checkbox: `[x] baseline`, `[x] vit`, `[ ] resnet`.
  * Chế độ logic: **AND** (phải có đủ các tag) hoặc **OR** (chỉ cần 1 trong các tag).
* **Quản lý Tags nhanh**: Cho phép thêm/xóa tag của một Run trực tiếp từ giao diện (Live Tagging) mà không cần can thiệp code.

---

## 🚀 PHẦN II: PILLAR B — 6 TÍNH NĂNG ĐỘT PHÁ GAME-CHANGER (KILLER INNOVATIONS)

### 5. Code Time-Machine (1-Click Fork & Git Time Travel)

#### Bối cảnh & Khác biệt vượt trội
Các công cụ đối thủ (WandB, MLflow) chỉ ghi commit hash dưới dạng chuỗi text thụ động. Nếu lúc train bạn chưa commit hết file (dirty state), hoặc dự án đã trôi qua 30 commit khác, bạn không thể nào tái hiện lại trạng thái mã nguồn lúc đó. Runprint lưu trữ cả commit SHA lẫn git dirty patch.

#### Đặc tả Kỹ thuật
* **Nút bấm trên UI Header**: `[ Fork Run to Working Tree ]` / `[ Checkout to New Branch ]`.
* **Cơ chế hoạt động**:
  1. Gọi API `/api/runs/<run_id>/fork`.
  2. Tạo branch git mới: `git checkout -b reproduce/<run_id> <commit_sha>`.
  3. Áp dụng tự động patch diff (nếu run đó có uncommitted changes): `git apply patch.diff`.
  4. Hiển thị thông báo toast: *"Đã đưa mã nguồn về đúng trạng thái lịch sử của run <run_id> trên branch mới"*.
* **Ý nghĩa**: Biến Runprint thành "cỗ máy xuyên không", mở đường cho việc thử nghiệm các ý tưởng mới từ các checkpoint lịch sử thành công.

---

### 6. Auto-Paper & LaTeX Table Generator (Trợ Lý Sinh Báo Cáo & Mã LaTeX Chuẩn IEEE/NeurIPS)

#### Bối cảnh & Khác biệt vượt trội
Các nhà nghiên cứu thường tốn hàng giờ đồng hồ gõ tay số liệu vào bảng LaTeX khi viết bài báo khoa học. Runprint biến việc này thành 1 click chuột.

#### Đặc tả Kỹ thuật
* **Giao diện**: Trong màn hình so sánh (Compare View) hoặc chọn nhiều runs từ Leaderboard:
  * Nhấn nút: `[ Generate LaTeX Table ]`.
* **Đầu ra tự động**:
  ```latex
  \begin{table}[htbp]
  \centering
  \caption{Ablation Study and Benchmark Comparison across Runprint Experiments}
  \label{tab:runprint_benchmark}
  \begin{tabular}{lcccccc}
  \toprule
  \textbf{Experiment Run} & \textbf{Epochs} & \textbf{Batch} & \textbf{LR} & \textbf{Loss $\downarrow$} & \textbf{Val Acc $\uparrow$} & \textbf{Score} \\
  \midrule
  QR-20260920-D776-v1 & 4 & 64 & 0.001 & \textbf{0.3120} & \textbf{0.9095} & 70/100 \\
  QR-20260919-ACCF-v1 & 4 & 32 & 0.001 & 0.4390 & 0.8390 & 70/100 \\
  QR-20260918-B102-v1 & 2 & 16 & 0.005 & 0.8920 & 0.6540 & 90/100 \\
  \bottomrule
  \end{tabular}
  \end{table}
  ```
* **Tự động in đậm (`\textbf{...}`)**: Tự nhận diện giá trị tốt nhất (Min đối với Loss, Max đối với Accuracy/F1).
* **Sinh đoạn văn phân tích Ablation Study (AI-Assisted Markdown Summary)**:
  * *"Việc tăng batch size từ 32 lên 64 giúp tốc độ tăng 1.8x và cải thiện Val Accuracy từ 83.9% lên 90.95% với mức loss thấp nhất đạt 0.3120."*

---

### 7. Zero-Server Shareable Interactive HTML (Báo Cáo Độc Lập 1 File Duy Nhất)

#### Bối cảnh & Khác biệt vượt trội
Hiện nay để chia sẻ dashboard, người ta phải chụp ảnh màn hình hoặc mở mạng nội bộ phức tạp. Tính năng này cho phép gửi 1 file HTML duy nhất qua Zalo, Email, Slack mà người nhận mở lên vẫn có trải nghiệm đồ thị tương tác đỉnh cao.

#### Đặc tả Kỹ thuật
* **Cơ chế Single-File Bundle**:
  * Backend đọc template HTML của dashboard.
  * Injects toàn bộ CSS, JS icons (SVG), dữ liệu của Run (`manifest.json`, `metrics.jsonl`, `stdout.log`, `hardware_specs`) thành một chuỗi JSON nén nhúng sẵn trong thẻ `<script id="embedded-runprint-data">`.
  * Không phụ thuộc bất kỳ API server hay internet CDN nào (100% offline-compatible).
* **Khả năng tương tác của file HTML độc lập**:
  * Zoom/pan đồ thị SVG, bật tắt các series metric.
  * Lọc tìm kiếm log terminal có highlight màu ANSI.
  * Xem cấu hình phần cứng, code diff, thông số môi trường.

---

### 8. Parallel Coordinates & Parameter Importance Radar (Biểu Đồ Tọa Độ Song Song Cho Hyperparameter Sweeps)

#### Bối cảnh & Khác biệt vượt trội
Khi thực hiện tinh chỉnh nhiều siêu tham số đồng thời (Learning rate, Batch size, Dropout, Weight decay, Optimizers), mắt người không thể nhận ra tham số nào thực sự tạo nên sự khác biệt nếu chỉ nhìn bảng số.

#### Đặc tả Kỹ thuật
* **Biểu đồ Tọa độ Song song (Interactive SVG Parallel Coordinates)**:
  * Mỗi trục dọc đại diện cho 1 tham số hoặc 1 metric kết quả:  
    `[Learning Rate]` $\longrightarrow$ `[Batch Size]` $\longrightarrow$ `[Dropout]` $\longrightarrow$ `[Val Loss]` $\longrightarrow$ `[Val F1-Score]`.
  * Mỗi đường chỉ màu biểu diễn 1 lần chạy (Run), màu sắc được ánh xạ theo giá trị metric (ví dụ: Xanh lá = F1 cao, Đỏ = F1 thấp).
* **Tương tác Quét vùng (Brush Filtering)**:
  * Người dùng dùng chuột quét chọn vùng `Val F1-Score > 0.88` trên trục cuối cùng.
  * Biểu đồ tự động làm mờ tất cả các đường không thỏa mãn, làm nổi bật đường đi của các siêu tham số dẫn đến kết quả cao nhất.
* **Chỉ số Tác động (Hyperparameter Importance Score)**:
  * Sử dụng thuật toán Random Forest Regressor / ANOVA F-test đơn giản (viết bằng Python stdlib) để tính % tầm quan trọng:  
    `Learning Rate: 58% | Dropout: 24% | Batch Size: 12% | Optimizer: 6%`.

---

### 9. Hardware Bottleneck & Green AI Carbon Profiler (Chẩn Đoán Nghẽn Phần Cứng & Đo Mức Tiêu Thụ Điện)

#### Bối cảnh & Khác biệt vượt trội
Rất nhiều kỹ sư ML gặp tình trạng GPU chỉ chạy 20-30% công suất vì CPU đọc dữ liệu từ ổ cứng (DataLoader) quá chậm mà không hề hay biết. Ngoài ra, các hội nghị AI hàng đầu hiện nay đều khuyến khích báo cáo mức tiêu thụ năng lượng (Green AI).

#### Đặc tả Kỹ thuật
* **Bộ đo Realtime trong lúc chạy**:
  * Tự động lấy mẫu GPU Compute Utilization, VRAM Usage, CPU Utilization, RAM I/O mỗi 2 giây qua background thread siêu nhẹ.
* **Hệ thống Cảnh báo Nghẽn Cổ Chai Thông Minh (Bottleneck Diagnostic Engine)**:
  * Nếu `GPU_Util < 40%` trong khi `CPU_Util > 90%` kéo dài quá 30 giây:  
    $\longrightarrow$ Hiện huy hiệu cảnh báo vàng trên Cockpit:  
    `⚠️ DataLoader Bottleneck Detected: GPU đang bị 'đói dữ liệu' do CPU xử lý ảnh chậm. Khuyến nghị: Tăng num_workers hoặc bật pin_memory=True.`
* **Green AI Carbon Calculator**:
  * Tính toán điện năng ước tính: $\text{Energy (kWh)} = \frac{TDP \times \text{Duration (hours)} \times \text{Average Utilization}}{1000}$.
  * Quy đổi ra lượng khí thải $CO_2$ tương đương ($gCO_2eq$) dựa trên chỉ số phát thải lưới điện tiêu chuẩn.
  * Xuất kết quả vào Reproducibility Report phục vụ nộp bài báo.

---

### 10. Visual Artifacts Timeline Slider (Thước Phim Tiến Hóa Predictions Theo Epoch)

#### Bối cảnh & Khác biệt vượt trội
Đối với Computer Vision, Y tế (Medical Imaging), hoặc Generative AI, con số Loss hay Accuracy không thể nói lên tất cả. Nhà nghiên cứu cần nhìn thấy tận mắt hình ảnh phân đoạn (Segmentation mask) hoặc bounding box của mô hình tiến bộ qua từng epoch như thế nào.

#### Đặc tả Kỹ thuật
* **Hàm SDK mở rộng**:
  ```python
  # Trong vòng lặp train/eval:
  qr.log_image("validation_prediction.png", epoch=epoch, tag="eval", title="Lung Lesion Mask")
  ```
* **Giao diện Epoch Timeline Slider trên UI**:
  * Một tab chuyên biệt: **Visual Predictions Gallery**.
  * Thanh trượt Epoch Slider nằm dưới ảnh: Người dùng kéo từ Epoch 1 đến Epoch 20, ảnh đầu ra lập tức chuyển đổi mượt mà.
  * Hỗ trợ chế độ so sánh 2 ảnh: Kéo thanh trượt rèm (Before/After Slider) giữa ảnh Ground Truth và ảnh Model Prediction tại epoch hiện tại.

---

## 📅 LỘ TRÌNH TRIỂN KHAI CHI TIẾT (IMPLEMENTATION PHASES)

| Giai Đoạn | Tên Giai Đoạn | Các Tính Năng Triển Khai | Mục Tiêu & Sản Phẩm Đầu Ra |
| :--- | :--- | :--- | :--- |
| **Phase 1** *(Ưu tiên 1)* | **Core Usability & Production Grid** | • **Tính năng 1**: Runs Leaderboard Table View<br>• **Tính năng 4**: Compound Filter & Multi-Tag Matrix | Người dùng quản lý, tìm kiếm và xuất dữ liệu hàng trăm thí nghiệm trong 1 bảng tính trực quan. |
| **Phase 2** *(Ưu tiên 2)* | **Ultimate Sharing & Paper Tools** | • **Tính năng 2**: Reproducibility Bundle (.zip)<br>• **Tính năng 6**: Auto-Paper & LaTeX Table Generator<br>• **Tính năng 7**: Zero-Server Standalone HTML | Phục vụ trực tiếp việc viết bài báo khoa học, nộp Overleaf và chia sẻ kết quả độc lập cho người khác. |
| **Phase 3** *(Ưu tiên 3)* | **Deep Diagnostics & Sweeps** | • **Tính năng 5**: Code Time-Machine Fork<br>• **Tính năng 3**: Checkpoint & Disk Pruner<br>• **Tính năng 8**: Parallel Coordinates Radar | Tối ưu hóa dung lượng ổ cứng, trực quan hóa siêu tham số và quay ngược mã nguồn lịch sử. |
| **Phase 4** *(Nâng cao)* | **Advanced Multimodal & Green AI** | • **Tính năng 9**: Hardware Bottleneck & Carbon Profiler<br>• **Tính năng 10**: Visual Artifacts Timeline Slider | Hỗ trợ sâu cho Computer Vision/Medical AI và tiêu chuẩn Green AI quốc tế. |

---

## 🎯 Kết Luận

Kế hoạch 10 tính năng này định vị **Runprint** không chỉ là một công cụ ghi log đơn thuần, mà là một **Hệ Điều Hành Thực Nghiệm (Experiment Operating System)** hoàn chỉnh:
1. **Minh bạch tuyệt đối (Absolute Reproducibility)**.
2. **Tiện dụng tối đa cho nghiên cứu (Zero friction for papers & sharing)**.
3. **Thẩm mỹ công nghệ cao (High-end modern design & realtime speed)**.

*Toàn bộ các yêu cầu kỹ thuật trên sẽ là kim chỉ nam để triển khai từng bước cho đến khi chốt bản v1.0 chính thức.*
