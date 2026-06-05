import torch
import gradio as gr
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel


# =========================
# Cấu hình model
# =========================

BASE_MODEL = "Qwen/Qwen2.5-0.5B-Instruct"

# Nếu thư mục model nằm cùng cấp với main.py
ADAPTER_PATH = "./legal_chatbot_model"

device = "cuda" if torch.cuda.is_available() else "cpu"

print("Device:", device)


# =========================
# Load tokenizer
# =========================

tokenizer = AutoTokenizer.from_pretrained(
    ADAPTER_PATH,
    trust_remote_code=True,
    use_fast=False
)

if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token


# =========================
# Load base model + LoRA adapter
# =========================

if device == "cuda":
    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        torch_dtype=torch.float16,
        device_map="auto",
        trust_remote_code=True,
    )
else:
    base_model = AutoModelForCausalLM.from_pretrained(
        BASE_MODEL,
        torch_dtype=torch.float32,
        trust_remote_code=True,
    )

    base_model.to("cpu")

model = PeftModel.from_pretrained(
    base_model,
    ADAPTER_PATH
)

model.eval()

print("Load model thành công!")


# =========================
# Prompt
# =========================

def build_prompt(question):
    return f"""Bạn là chatbot tư vấn pháp luật Việt Nam.
Hãy trả lời ngắn gọn, rõ ràng, đúng trọng tâm.
Nếu có thể, hãy nêu căn cứ pháp lý và lời khuyên thực tế.

Câu hỏi:
{question}

Trả lời:"""


# =========================
# Hàm chatbot
# =========================

def legal_chatbot(message, history):
    if message is None or message.strip() == "":
        return "Bạn hãy nhập câu hỏi pháp luật cần tư vấn."

    prompt = build_prompt(message)

    inputs = tokenizer(
        prompt,
        return_tensors="pt",
        truncation=True,
        max_length=1024
    )

    model_device = next(model.parameters()).device
    inputs = {k: v.to(model_device) for k, v in inputs.items()}

    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=512,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
            repetition_penalty=1.1,
            pad_token_id=tokenizer.pad_token_id,
            eos_token_id=tokenizer.eos_token_id,
        )

    text = tokenizer.decode(outputs[0], skip_special_tokens=True)

    if "Trả lời:" in text:
        answer = text.split("Trả lời:")[-1].strip()
    else:
        answer = text.strip()

    return answer


# =========================
# Giao diện Gradio giống Kaggle
# =========================

custom_css = """
.gradio-container {
    max-width: 1000px !important;
    margin: auto !important;
}

#title {
    text-align: center;
}

#subtitle {
    text-align: center;
    color: #666;
    margin-bottom: 20px;
}
"""

with gr.Blocks(css=custom_css, theme=gr.themes.Soft()) as demo:
    gr.Markdown(
        """
        # Legal Chatbot - Tư vấn pháp luật Việt Nam
        """,
        elem_id="title"
    )

    gr.Markdown(
        """
        Nhập câu hỏi pháp luật, chatbot sẽ trả lời dựa trên model đã fine-tune.
        """,
        elem_id="subtitle"
    )

    gr.ChatInterface(
        fn=legal_chatbot,
        examples=[
            "Người lao động nghỉ việc có cần báo trước không?",
            "Tự ý sửa giấy tờ trong hồ sơ có vi phạm pháp luật không?",
            "Người chưa đủ 18 tuổi có được ký hợp đồng lao động không?",
            "Nếu công ty chậm trả lương thì người lao động có quyền gì?",
        ],
        textbox=gr.Textbox(
            placeholder="Nhập câu hỏi pháp luật tại đây...",
            container=False,
            scale=7
        ),
    )


demo.launch(
    server_name="127.0.0.1",
    server_port=7860,
    share=False
)