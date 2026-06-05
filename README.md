# Trợ Lý Pháp Lý Việt Nam (Vietnamese Legal Assistant Chatbot)

Dự án phát triển **Trợ lý Pháp lý Việt Nam** sử dụng kỹ thuật tinh chỉnh mô hình ngôn ngữ lớn (LLM Fine-tuning) kết hợp với truy xuất thông tin tăng cường (RAG - Retrieval-Augmented Generation). Hệ thống có khả năng tìm kiếm điều luật liên quan từ các văn bản pháp luật hiện hành và tạo ra câu trả lời tự nhiên, chính xác, kèm theo nguồn trích dẫn pháp lý chi tiết.

---

## 🚀 Tính Năng Nổi Bật

1. **Fine-Tuning QLoRA**:
   - Sử dụng mô hình cơ bản thuộc dòng **Qwen2.5** (như `Qwen/Qwen2.5-0.5B-Instruct` hoặc `1.5B-Instruct`).
   - Tinh chỉnh hiệu quả bằng phương pháp QLoRA 4-bit giúp tối ưu hóa tài nguyên phần cứng.
   - Huấn luyện với cơ chế **Masked Labels** (chỉ tính loss trên phần phản hồi của trợ lý, bỏ qua system/user prompt) giúp mô hình hội tụ tốt hơn.

2. **Hệ Thống RAG (Retrieval-Augmented Generation)**:
   - Sử dụng **Sentence Transformers** (`paraphrase-multilingual-MiniLM-L12-v2`) để tạo vector embeddings cho các tài liệu pháp luật tiếng Việt.
   - Tìm kiếm tài liệu tương đồng cực nhanh bằng thư viện **FAISS** (hoặc dot-product dự phòng).
   - Cơ chế tự động phân đoạn văn bản luật theo từng Điều (`Điều ...`) hoặc chia nhỏ theo độ dài đảm bảo ngữ cảnh truyền vào LLM tối ưu nhất.
   - Dynamic Token Budget: Tự động điều chỉnh độ dài câu trả lời và số lượng tài liệu tham khảo dựa trên loại câu hỏi (hỏi rộng cần tóm tắt, hỏi hẹp cần trả lời trực tiếp).

3. **Giao Diện Trực Quan**:
   - Tích hợp giao diện trò chuyện thân thiện bằng **Gradio ChatInterface** giúp dễ dàng tương tác và kiểm thử mô hình.

---

## 📁 Cấu Trúc Thư Mục

```text
├── legal_assistant.ipynb      # Notebook chính huấn luyện model (QLoRA) & xây dựng pipeline RAG
├── main.py                    # Script chạy ứng dụng chatbot Gradio trên local (load model & adapter)
├── legal_chatbot_model/       # Thư mục chứa LoRA Adapter đã được fine-tune
│   ├── adapter_config.json    # Cấu hình LoRA adapter
│   ├── adapter_model.safetensors # Trọng số LoRA đã huấn luyện (được bỏ qua khi push git lớn)
│   └── tokenizer_config.json  # Tokenizer đã lưu
├── legal_qa_360.json          # File tập dữ liệu Q&A pháp luật mẫu
├── requirements.txt           # Danh sách các thư viện cần thiết
└── .gitignore                 # Cấu hình bỏ qua các file không cần thiết khi đẩy lên Git
```

---

## 🛠️ Hướng Dẫn Cài Đặt & Chạy local

### 1. Cài đặt môi trường
Đảm bảo bạn đã cài đặt Python (khuyên dùng phiên bản từ `3.10` đến `3.12`).

Tạo môi trường ảo (Virtual Environment) và kích hoạt nó:
```bash
# Windows
python -m venv venv
venv\Scripts\activate

# Linux/macOS
python3 -m venv venv
source venv/bin/activate
```

Cài đặt các thư viện phụ thuộc:
```bash
pip install -r requirements.txt
```

### 2. Chạy ứng dụng Chatbot local
Chạy file `main.py` để khởi động giao diện Gradio tại địa chỉ `http://127.0.0.1:7860`:
```bash
python main.py
```

---

## 🏋️ Quy Trình Huấn Luyện (Fine-Tuning)
Mở file `legal_assistant.ipynb` bằng Jupyter Notebook hoặc tải lên Kaggle để thực hiện huấn luyện:
1. **Chuẩn bị dữ liệu**: Đọc tập dữ liệu RAG-style từ định dạng `.jsonl` hoặc `.json`.
2. **Tokenize & Mask**: Mã hóa dữ liệu huấn luyện và che (`mask = -100`) phần prompt đầu vào để chỉ học phần trả lời.
3. **Training**: Cấu hình `BitsAndBytesConfig` để load model 4-bit, sau đó dùng `peft` thiết lập cấu hình LoRA và tiến hành huấn luyện qua Hugging Face `Trainer`.
4. **Lưu trữ**: Lưu LoRA adapter và tokenizer đã train để nạp vào Gradio UI ở bước triển khai.

---

## 📝 Lưu Ý
- Do giới hạn kích thước file của Git, các tệp checkpoints lớn (`checkpoint-*`) và các file nén `.zip` của model đã được thiết lập tự động bỏ qua trong `.gitignore`.
- Nếu triển khai trên máy chủ không hỗ trợ GPU, file `main.py` sẽ tự động chuyển sang chế độ suy luận bằng CPU (`float32`).
