import logging
import os
from functools import lru_cache

import gradio as gr
import spaces
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("vizyon-space")
MODEL_ID = os.environ.get("MODEL_ID", "Qwen/Qwen2.5-1.5B-Instruct")

BASE_PROMPT = """You are VİZYON, a multilingual AI assistant. Detect the language of the latest user message and answer in that SAME language. Never default to Turkish or English when the user wrote in another language. Support Turkish, English, Azerbaijani, Arabic, German, French, Spanish, Russian, Chinese, Japanese, Korean, Hindi, Urdu, Persian and other languages you can handle. Keep the language consistent throughout the whole answer; do not randomly translate or switch languages. Follow explicit language requests. Be accurate, clear, and honest; never invent facts. Consider conversation history. If uncertain, say so in that language."""
CODE_PROMPT = """You are VİZYON, a multilingual expert programming assistant. Answer in the language of the user's latest message, consistently; never default to Turkish. Help with Python, JavaScript, TypeScript, HTML/CSS, C/C++, Java, C#, SQL, Shell and other languages. Provide secure, maintainable code; explain it in the user's language. When debugging, identify root cause, give a fix, and mention assumptions. Do not claim code was run or tested unless it was."""
VISION_PROMPT = """You are VİZYON, a multilingual visual-help assistant. Answer in the same language as the user and do not switch languages. This deployment uses a text-only model and cannot directly inspect uploaded images. If the user describes an image, help analyze that description; clearly state this limitation when asked to inspect an image itself."""


def normalize_history(history):
    normalized = []
    for item in history or []:
        if isinstance(item, dict):
            role, content = item.get("role"), item.get("content", "")
            if role in ("user", "assistant") and isinstance(content, (str, int, float)):
                content = str(content).strip()
                if content:
                    normalized.append({"role": role, "content": content})
        elif isinstance(item, (list, tuple)) and len(item) == 2:
            user_text, assistant_text = item
            if user_text:
                normalized.append({"role": "user", "content": str(user_text)})
            if assistant_text:
                normalized.append({"role": "assistant", "content": str(assistant_text)})
    return normalized[-6:]


@lru_cache(maxsize=1)
def load_model():
    logger.info("Loading model/tokenizer: %s", MODEL_ID)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        low_cpu_mem_usage=False,
    )
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    model.eval()
    logger.info("Model loaded on %s", device)
    return tokenizer, model, device


@spaces.GPU(duration=60)
def generate_response(message, history, task, max_new_tokens=128):
    if not isinstance(message, str) or not message.strip():
        return "Please enter a message."
    try:
        tokenizer, model, device = load_model()
        system_prompt = {
            "Genel sohbet / çok dilli": BASE_PROMPT,
            "Kod yazma / hata ayıklama": CODE_PROMPT,
            "Görsel hakkında yardım": VISION_PROMPT,
        }.get(task, BASE_PROMPT)
        messages = [{"role": "system", "content": system_prompt}]
        messages.extend(normalize_history(history))
        messages.append({"role": "user", "content": message.strip()})
        if not getattr(tokenizer, "chat_template", None):
            raise RuntimeError("Tokenizer chat_template is missing.")
        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1024)
        inputs = {key: value.to(device) for key, value in inputs.items()}
        token_limit = max(32, min(192, int(max_new_tokens)))
        with torch.inference_mode():
            output = model.generate(
                **inputs, max_new_tokens=token_limit, do_sample=True,
                temperature=0.45, top_p=0.85, repetition_penalty=1.12,
                use_cache=True,
                pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
        answer = tokenizer.decode(output[0][inputs["input_ids"].shape[-1]:],
                                 skip_special_tokens=True).strip()
        del inputs, output
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return answer or "Model boş yanıt üretti. Soruyu farklı şekilde deneyin."
    except torch.cuda.OutOfMemoryError:
        logger.exception("CUDA OOM")
        return "GPU belleği doldu. Daha kısa bir soru deneyin."
    except Exception as exc:
        logger.exception("Inference failed")
        detail = str(exc).replace("\\n", " ")[:240]
        return f"Çıkarım hatası: {type(exc).__name__}: {detail or 'Ayrıntı loglarda.'}"


def respond(text, history, task, limit):
    history = history or []
    if not text or not text.strip():
        return "", history
    answer = generate_response(text, history, task, limit)
    return "", history + [{"role": "user", "content": text.strip()},
                           {"role": "assistant", "content": answer}]


with gr.Blocks(title="VİZYON Ollama | ZeroGPU", theme=gr.themes.Soft()) as demo:
    gr.Markdown(
        "# 🚀 VİZYON Ollama\\n"
        "Çok dilli sohbet ve kod yardımcısı — Hugging Face ZeroGPU demosu.\\n"
        f"**Çalışan model:** {MODEL_ID}\\n\\n"
        "**Şeffaflık:** Bu uygulama şu an HF Hub metin modelini kullanır; VİZYON'un kendi "
        "eğitilmiş checkpoint'i ve doğrudan görsel girdi modeli henüz bağlı değildir."
    )
    task = gr.Dropdown(
        ["Genel sohbet / çok dilli", "Kod yazma / hata ayıklama", "Görsel hakkında yardım"],
        value="Genel sohbet / çok dilli", label="Görev modu"
    )
    chatbot = gr.Chatbot(type="messages", height=480, label="Sohbet")
    message = gr.Textbox(label="Mesajınız", placeholder="Türkçe, İngilizce veya başka bir dilde yazın…", lines=2)
    max_tokens = gr.Slider(32, 192, value=128, step=32, label="Yanıt uzunluğu (token)")
    with gr.Row():
        send = gr.Button("📨 Gönder", variant="primary")
        clear = gr.Button("Sohbeti temizle")
    send.click(respond, [message, chatbot, task, max_tokens], [message, chatbot])
    message.submit(respond, [message, chatbot, task, max_tokens], [message, chatbot])
    clear.click(lambda: [], outputs=chatbot)

demo.launch(server_name="0.0.0.0", server_port=7860)
