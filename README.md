# DAK - AIC 2026 Video Retrieval System

Hệ thống tìm kiếm video đa phương thức (Multimodal Video Retrieval) cho **Hội thi Thử thách Trí tuệ Nhân tạo TP.HCM (AIC 2026) - Vòng sơ tuyển**.

## Chức năng chính

- **Textual KIS (Known Item Search)**: Tìm kiếm khung hình video theo mô tả văn bản tiếng Việt / tiếng Anh sử dụng mô hình CLIP ViT-B/32.
- **TRAKE (Temporal Retrieval and Alignment of Key Events)**: Định vị chuỗi sự kiện diễn ra theo thứ tự thời gian trong cùng một video (Monotonic Sequence Alignment).
- **Giả lập R-Score & Final Score**: Đánh giá kết quả truy xuất chính xác theo công thức tính điểm của BTC ($R@k$ với $k \in \{1, 5, 20, 50, 100\}$ và $\text{Final Score} = \frac{1}{5}\sum R@k$).
- **Giao diện Web & REST API**: Dashboard kiểm thử kết quả trực quan và API phục vụ truy xuất thời gian thực (< 15ms latency).

## Thống kê dữ liệu (Batch 1)

- **Số lượng video**: 873 video (`L21_V001` - `L30_V100`).
- **Tổng số keyframes**: 177,321 khung hình (vectors 512 chiều).
- **Trích xuất đặc trưng**: CLIP ViT-B/32 (`openai/clip-vit-base-patch32`).

## Cài đặt & Chạy ứng dụng

### 1. Cài đặt thư viện
```bash
git clone https://github.com/nleins5/DAK_-AIChallenge.git
cd DAK_-AIChallenge
pip install torch transformers fastapi uvicorn deep-translator numpy Pillow
```

### 2. Xây dựng index
Nếu có dữ liệu đặc trưng CLIP trong thư mục `Downloads`:
```bash
python3 build_index.py
```

### 3. Khởi chạy Web Dashboard & API
```bash
python3 app.py
```
Mở trình duyệt truy cập: `http://127.0.0.1:8000`

## API Endpoints

- `POST /api/search/kis`: Search KIS (`{"query": "mô tả", "top_k": 100}`)
- `POST /api/search/trake`: Search TRAKE (`{"events": ["sự kiện 1", "sự kiện 2"], "top_k": 100}`)
- `POST /api/evaluate`: Giả lập R-Score & Final Score
- `GET /api/stats`: Thống kê hệ thống và bộ dữ liệu
