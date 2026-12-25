import os
import gradio as gr
import spaces
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

MODEL_ID = os.environ.get("MODEL_ID", "Qwen/Qwen2.5-1.5B-Instruct")
SYSTEM_PROMPT = "Sen VİZYON 2027 yapay zekâ asistanısın. Türkçe yanıt ver; açık, doğru ve yardımcı ol. Bilmediğin şeyleri uydurma."

@spaces.GPU(duration=120)
def generate_response(message, history, max_new_tokens=512):
    if not message or not message.strip():
        return "Lütfen bir mesaj yaz."

    # GPU/model yüklemesi istek sırasında yapılır, Space boot aşamasında değil.
    tokenizer = AutoTokenizer.from_pretrained(MODEL_ID, trust_remote_code=True)
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_ID,
        torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32,
        trust_remote_code=True,
    )
    if torch.cuda.is_available():
        model = model.to("cuda")
    model.eval()

    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    for turn in history or []:
        if isinstance(turn, dict) and turn.get("role") in ("user", "assistant"):
            messages.append({"role": turn["role"], "content": str(turn.get("content", ""))})
        elif isinstance(turn, (list, tuple)) and len(turn) == 2:
            user_text, assistant_text = turn
            if user_text:
                messages.append({"role": "user", "content": str(user_text)})
            if assistant_text:
                messages.append({"role": "assistant", "content": str(assistant_text)})

    messages.append({"role": "user", "content": message})
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt")
    if torch.cuda.is_available():
        inputs = {key: value.to("cuda") for key, value in inputs.items()}

    with torch.inference_mode():
        output = model.generate(
            **inputs, max_new_tokens=int(max_new_tokens),
            do_sample=True, temperature=0.7, top_p=0.9,
            pad_token_id=tokenizer.eos_token_id,
        )
    answer = tokenizer.decode(output[0][inputs["input_ids"].shape[-1]:], skip_special_tokens=True).strip()
    del model, tokenizer, inputs, output
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return answer or "Yanıt üretilemedi."

with gr.Blocks(title="VİZYON Ollama | ZeroGPU", theme=gr.themes.Soft()) as demo:
    gr.Markdown("# 🚀 VİZYON Ollama\nHugging Face ZeroGPU üzerinde sohbet demosu.\n**Model:** " + MODEL_ID)
    chatbot = gr.Chatbot(type="messages", height=480, label="Sohbet")
    message = gr.Textbox(label="Mesajınız", placeholder="Bir mesaj yazın…", lines=2)
    max_tokens = gr.Slider(64, 1024, value=512, step=64, label="Yanıt uzunluğu (token)")
    clear = gr.Button("Sohbeti temizle")

    def respond(text, history, limit):
        history = history or []
        if not text or not text.strip():
            return "", history
        answer = generate_response(text, history, limit)
        return "", history + [{"role": "user", "content": text}, {"role": "assistant", "content": answer}]

    message.submit(respond, [message, chatbot, max_tokens], [message, chatbot])
    clear.click(lambda: [], outputs=chatbot)

demo.launch(server_name="0.0.0.0", server_port=7860)
