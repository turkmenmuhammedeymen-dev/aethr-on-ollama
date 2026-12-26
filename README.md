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
GitHub deposunda Settings → Secrets and variables → Actions bölümünde HF_TOKEN adlı,
hedef Space'e yazma yetkisi olan Hugging Face token secret'ı tanımlanmalıdır.
Varsayılan model Qwen/Qwen2.5-1.5B-Instruct. Space Settings içinden MODEL_ID değiştirilebilir.
Bu demo HF Hub üzerindeki bir modeli yükler; AETHRION'ın kendi checkpoint'i değildir.

## Back4App Container API

Back4App Container deployment files are available in `Dockerfile`, `back4app/`, and `BACK4APP_DEPLOY.md`. This API gateway uses a remote Hugging Face inference endpoint; it does not host or train large model weights locally. Keep provider tokens in Back4App Environment Variables/Secrets, never in GitHub files.
