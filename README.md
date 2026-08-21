# DAK - AIC 2026 Preliminary Video Retrieval System 🚀
> **Hội Thi Thử Thách Trí Tuệ Nhân Tạo Thành Phố Hồ Chí Minh 2026 (AIC 2026) - Vòng Sơ Tuyển**

Hệ thống truy xuất video và căn chỉnh chuỗi sự kiện đa phương thức (Multimodal Video Retrieval & Event Sequence Alignment Engine) được tối ưu hóa cho bài toán **AIC 2026 Vòng Sơ Tuyển (Đợt 1)**.

---

## 🌟 Tính Năng Nổi Bật (Key Features)

1. **Textual KIS (Known Item Search)**:
   - Truy xuất khoảnh khắc video từ mô tả ngôn ngữ tự nhiên (Tiếng Việt / Tiếng Anh).
   - Tự động dịch mô tả Tiếng Việt bằng `deep-translator` trước khi mã hóa vector bằng CLIP ViT-B/32.
   - Tính toán Cosine Similarity trực tiếp trên ma trận vector 512 chiều được tối ưu hóa tăng tốc GPU (PyTorch MPS / CUDA / CPU).

2. **TRAKE (Temporal Retrieval and Alignment of Key Events)**:
   - Hỗ trợ truy vấn chuỗi $N$ khoảnh khắc sự kiện diễn ra theo thứ tự thời gian trong cùng một video.
   - Thuật toán căn chỉnh động (Dynamic Monotonic Alignment) tìm chuỗi khung hình tối ưu $t_1 < t_2 < ... < t_N$.

3. **Giả Lập Điểm Đánh Giá Chuẩn BTC (AIC 2026 R-Score & Final Score Simulator)**:
   - Giả lập công thức chấm điểm của Ban Tổ Chức:
     - **R-Score**: Kiểm tra chính xác $video\_id$ và khoảng $frame\_id \in [s, e]$.
     - **R@k**: Giá trị R-Score lớn nhất trong top $k$ với $k \in \{1, 5, 20, 50, 100\}$.
     - **Final Score**: Trung bình cộng $\frac{1}{5} \sum_{k} R@k$.

4. **Web Dashboard Trực Quan & API**:
   - Backend FastAPI siêu nhẹ, thời gian phản hồi API **< 15ms**.
   - Giao diện người dùng Modern Cinematic Dark Editorial Theme với hiệu ứng glassmorphism, hiển thị thứ hạng kết quả, điểm tương đồng và liên kết YouTube tương ứng.

---

## 📊 Thống Kê Dữ Liệu Đợt 1 (Batch 1 Dataset Statistics)

- **Số lượng Video**: 873 video (`L21_V001` đến `L30_V100`).
- **Tổng số Keyframes (Vectors)**: **177,321 vectors**.
- **Kích thước đặc trưng**: 512 chiều (`openai/clip-vit-base-patch32`).
- **Nguồn YouTube Metadata**: 873 file JSON từ `media-info`.

---

## 🛠️ Hướng Dẫn Cài Đặt & Chạy Hệ Thống

### 1. Yêu Cầu Tiền Đề (Prerequisites)
- Python >= 3.10
- PyTorch, Transformers, FastAPI, Uvicorn, Deep-Translator, NumPy

### 2. Cài Đặt Thư Viện (Installation)
```bash
git clone https://github.com/nleins5/DAK_-AIChallenge.git
cd DAK_-AIChallenge
pip install torch transformers fastapi uvicorn deep-translator numpy Pillow
```

### 3. Xây Dựng Chỉ Mục Vector (Build Vector Index)
Nếu bạn đã tải các file đặc trưng CLIP `.npy` và `media-info`:
```bash
python3 build_index.py
```
> Script sẽ quét 873 file đặc trưng, tạo ma trận tổng hợp `data/all_clip_features.npy` ($177,321 \times 512$) và file ánh chỉ mục `data/index_metadata.json`.

### 4. Khởi Chạy Server Backend & Web App
```bash
python3 app.py
```
Truy cập giao diện Web tại: **`http://127.0.0.1:8000`**

---

## 🔌 Danh Sách API (RESTful API Endpoints)

| HTTP Method | Endpoint | Mô Tả |
| :--- | :--- | :--- |
| `GET` | `/api/stats` | Lấy thống kê số lượng video, keyframe, model và thiết bị phần cứng đang dùng. |
| `POST` | `/api/search/kis` | Tìm kiếm Textual KIS (`{"query": "...", "top_k": 50}`). |
| `POST` | `/api/search/trake` | Tìm kiếm TRAKE Alignment (`{"events": ["...", "..."], "top_k": 10}`). |
| `POST` | `/api/evaluate` | Tính điểm giả lập R-Score & Final Score đối chiếu với đáp án chuẩn. |

---

## 📁 Cấu Trúc Thư Mục Project

```text
DAK_-AIChallenge/
├── app.py                 # FastAPI Web Application & REST API
├── build_index.py         # Pipeline trích xuất & xây dựng ma trận chỉ mục vector
├── search_engine.py       # Core Retrieval Engine (KIS, TRAKE, R-Score Evaluation)
├── static/
│   └── index.html         # Interactive Web Dashboard UI
├── data/
│   ├── .gitkeep
│   └── video_summary.json # Thống kê tóm tắt video đợt 1
├── README.md
└── .gitignore
```

---

## 📜 Giấy Phép & Bản Quyền (License)
Dự án được phát triển phục vụ cho **Hội Thi AIC 2026 (Thử Thách Trí Tuệ Nhân Tạo Thành Phố Hồ Chí Minh)**.
