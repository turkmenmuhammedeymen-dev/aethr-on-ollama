# VİZYON Ollama — Back4App Container deployment

This repository includes a lightweight Node.js API gateway intended for Back4App Containers.
It does **not** load model weights in the Back4App container. The container's job is to host
the API and securely call a remote Hugging Face Inference endpoint.

## Files
- `Dockerfile`: container image build instructions (Node 20)
- `back4app/main.js`: Express health and chat API
- `back4app/package.json`: dependencies and start command
- `back4app/.env.example`: environment-variable template (no real credentials)

## Configure Back4App
1. Create/use a Back4App **Container** deployment connected to this GitHub repository.
2. Build from repository root using the included `Dockerfile`.
3. Configure container port **8080** (or ensure Back4App's assigned `PORT` is passed through). The API gateway calls the public Space `/run/respond` endpoint; the Back4App container itself does not run model weights.
4. Add Environment Variables / Secrets in Back4App:
   - `HF_TOKEN`: optional server-side Hugging Face account token. Add it even for the public Space if you want requests authenticated against your HF account. The gateway sends it as `Authorization: Bearer ...`. It may help use account-level access/quota, but it does not reset ZeroGPU quota or guarantee unlimited runs. Create a token in Hugging Face Settings → Access Tokens, then store its full `hf_...` value here as a Back4App secret; never paste it into the repository or browser code.
   - ``VIZYON_SPACE_URL`: default `https://vizyon2027-vizyon-ollama.hf.space` (the working VİZYON Ollama Space). `HF_MODEL` is retained for response metadata.
   - `HF_API_URL`: default Hugging Face OpenAI-compatible chat-completions router URL.
5. Deploy and test `GET /health` and `GET /`. Then configure the deployed gateway URL in the AETHRION frontend only if you intend to call this standalone gateway directly; the current AETHRION Parse Cloud Code adapter calls the HF Space itself.

## API
`GET /api/models` lists the model. `GET /health` checks the gateway. `POST /api/chat` JSON body:
```json
{
  "message": "Python'da dosya nasıl okunur?",
  "mode": "code",
  "history": [],
  "max_tokens": 256
}
```
Supported modes: `chat`, `code`, `visual`. Response: `{ "answer": "...", "model": "...", "provider": "..." }`. OpenAI-compatible `POST /v1/chat/completions` is also available (CORS enabled; basic IP rate limit 25 requests/minute). The gateway calls the Space `/run/respond` endpoint; model weights are not hosted in the Back4App container.

## Credentials
Back4App Parse App ID and JavaScript Key are not required for this container API. If Parse SDK/cloud functions
are added later, use the appropriate Parse configuration. Never commit a Master Key, HF token, or other secret
to this repository; set secrets in the hosting dashboard. Do not put server credentials in browser JavaScript.

## Limitations
- This is an API gateway, not model training or a local GPU inference server.
- Text-only model endpoint cannot analyze uploaded images or generate images unless a suitable multimodal
  or image-generation model/provider is configured separately.
- Hugging Face inference availability, rate limits, and billing/quota depend on the selected provider/token.
- The current Hugging Face Gradio Space files remain separate; this Docker deployment does not automatically
  replace the HF Space UI.
