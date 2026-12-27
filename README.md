---
title: Vizyon Ollama
emoji: 🚀
colorFrom: blue
colorTo: purple
sdk: gradio
sdk_version: 4.44.0
app_file: app.py
hardware: zero-gpu
pinned: false
---

# VİZYON Ollama

GitHub Actions ile uygulama vizyon2027/vizyon-ollama Hugging Face Space'ine aktarılır.
GitHub Actions için HF_TOKEN adlı, hedef Space'e yazma yetkisi olan token secret'ı gerekir.
Back4App Container kullanırken aynı isimli HF_TOKEN değerini Back4App Environment Variables / Secrets içine
ayrıca ekleyebilirsin. Back4App token'ı server-side Authorization: Bearer başlığıyla Space'e iletir.
Token kimlik doğrular; ZeroGPU kotasını sıfırlamaz ve sınırsız kullanım garantisi vermez.
Varsayılan model Qwen/Qwen2.5-1.5B-Instruct. Space Settings içinden MODEL_ID değiştirilebilir.
Bu demo HF Hub üzerindeki bir modeli yükler; AETHRION'ın kendi checkpoint'i değildir.

## Back4App Container API

Back4App Container deployment files are available in `Dockerfile`, `back4app/`, and `BACK4APP_DEPLOY.md`. This API gateway uses a remote Hugging Face inference endpoint; it does not host or train large model weights locally. Keep provider tokens in Back4App Environment Variables/Secrets, never in GitHub files.


## VİZYON Ollama API routes
- `GET /health` — gateway status and connected Space URL
- `GET /api/models` — model listing
- `POST /api/chat` — VİZYON chat, code, or visual-help mode
- `POST /v1/chat/completions` — OpenAI-style compatibility route

Back4App calls the running public Gradio Space at `https://vizyon2027-vizyon-ollama.hf.space/run/respond`. Configure `VIZYON_SPACE_URL` in Back4App if the Space URL changes. This is a remote inference bridge; the model weights run in the HF Space, not in Back4App. Basic IP rate limiting and CORS are included. The small 1.5B instruct model is multilingual, but prompt improvements cannot guarantee equal fluency in every language; evaluate each language and consider larger checkpoints if quality remains weak.
