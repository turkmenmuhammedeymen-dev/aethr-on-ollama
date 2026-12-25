import logging
import os
from functools import lru_cache

import gradio as gr
import spaces
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("vizyon-space")

# Smaller default model is more practical on limited ZeroGPU quotas.
MODEL_ID = os.environ.get("MODEL_ID", "Qwen/Qwen2.5-0.5B-Instruct")
SYSTEM_PROMPT = (
    "Sen VİZYON 2027 yapay zekâ asistanısın. Türkçe yanıt ver; "
    "açık, doğru ve yardımcı ol. Bilmediğin şeyleri uydurma. "
    "Kullanıcının isteğini doğrudan yanıtla ve önceki konuşmayı dikkate al."
)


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
    # Keep only the latest few turns to limit tokenization and inference time.
    return normalized[-6:]


@lru_cache(maxsize=1)
def load_model():
    logger.info("Loading model/tokenizer: %s", MODEL_ID)
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        low_cpu_mem_usage=True,
        trust_remote_code=True,
    )
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    model.eval()
    logger.info("Model loaded on %s", device)
    return tokenizer, model, device


@spaces.GPU(duration=60)
def generate_response(message, history, max_new_tokens=128):
    if not isinstance(message, str) or not message.strip():
        return "Lütfen bir mesaj yaz."

    try:
        tokenizer, model, device = load_model()
        messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        messages.extend(normalize_history(history))
        messages.append({"role": "user", "content": message.strip()})

        if not getattr(tokenizer, "chat_template", None):
            raise RuntimeError("Tokenizer chat_template tanımlı değil.")

        prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=1024)
        inputs = {key: value.to(device) for key, value in inputs.items()}
        token_limit = max(32, min(192, int(max_new_tokens)))

        with torch.inference_mode():
            output = model.generate(
                **inputs,
                max_new_tokens=token_limit,
                do_sample=True,
                temperature=0.7,
                top_p=0.9,
                repetition_penalty=1.08,
                use_cache=True,
                pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )

        answer = tokenizer.decode(output[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True).strip()
        del inputs, output
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        return answer or "Model boş yanıt üretti. Soruyu farklı şekilde deneyin."

    except torch.cuda.OutOfMemoryError:
        logger.exception("CUDA OOM")
        return "GPU belleği doldu. Daha kısa bir soru deneyin."
    except Exception as exc:
        logger.exception("Inference failed")
        detail = str(exc).replace("\n", " ")[:240]
        return f"Çıkarım hatası: {type(exc).__name__}: {detail or 'Ayrıntı loglarda.'}"


def respond(text, history, limit):
    history = history or []
    if not text or not text.strip():
        return "", history
    answer = generate_response(text, history, limit)
    return "", history + [
        {"role": "user", "content": text.strip()},
        {"role": "assistant", "content": answer},
    ]


with gr.Blocks(title="VİZYON Ollama | ZeroGPU", theme=gr.themes.Soft()) as demo:
    gr.Markdown(
        "# 🚀 VİZYON Ollama\n"
        "Hugging Face ZeroGPU üzerinde sohbet demosu.\n"
        f"**Model:** {MODEL_ID}\n\n"
        "Bu demo HF Hub modelini kullanır; VİZYON'un kendi eğitilmiş checkpoint'i değildir."
    )
    chatbot = gr.Chatbot(type="messages", height=480, label="Sohbet")
    message = gr.Textbox(label="Mesajınız", placeholder="Mesajınızı yazın…", lines=2)
    max_tokens = gr.Slider(32, 192, value=128, step=32, label="Yanıt uzunluğu (token)")
    with gr.Row():
        send = gr.Button("📨 Gönder", variant="primary")
        clear = gr.Button("Sohbeti temizle")
    send.click(respond, [message, chatbot, max_tokens], [message, chatbot])
    message.submit(respond, [message, chatbot, max_tokens], [message, chatbot])
    clear.click(lambda: [], outputs=chatbot)

demo.launch(server_name="0.0.0.0", server_port=7860)
