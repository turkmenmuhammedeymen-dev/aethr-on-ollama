const express = require("express");

const app = express();
app.use(express.json({ limit: "1mb" }));

const PORT = Number(process.env.PORT || 8080);
const HF_TOKEN = process.env.HF_TOKEN || "";
const HF_MODEL = process.env.HF_MODEL || "Qwen/Qwen2.5-0.5B-Instruct";
const HF_API_URL = process.env.HF_API_URL || "https://router.huggingface.co/v1/chat/completions";

const SYSTEM_PROMPTS = {
  chat: "You are VİZYON, a helpful multilingual AI assistant. Reply in the user's language (Turkish, English, or another language they use). Be accurate, clear, and honest. Never claim to have run code or accessed information you have not.",
  code: "You are VİZYON, a strong programming assistant. Help debug and write secure, correct, maintainable code in common programming languages. Explain root cause and fixes in the user's language. Do not claim code was executed or tested unless it was.",
  visual: "You are VİZYON, a visual-help assistant. This API currently connects to a text model and cannot directly view uploaded images. Help with image descriptions supplied by the user and clearly state this limitation."
};

app.get("/", (_req, res) => {
  res.json({ service: "VİZYON Back4App API", status: "ok", model: HF_MODEL, note: "Model inference is provided remotely; no model weights run in this container." });
});

app.get("/health", (_req, res) => res.status(200).json({ status: "healthy" }));

app.post("/api/chat", async (req, res) => {
  try {
    const { message, history = [], mode = "chat", max_tokens = 256 } = req.body || {};
    if (typeof message !== "string" || !message.trim()) {
      return res.status(400).json({ error: "message must be a non-empty string" });
    }
    if (!HF_TOKEN) {
      return res.status(503).json({ error: "Server is not configured: HF_TOKEN environment secret is missing." });
    }
    const system = SYSTEM_PROMPTS[mode] || SYSTEM_PROMPTS.chat;
    const safeHistory = Array.isArray(history)
      ? history.slice(-8).filter(x => x && ["user", "assistant"].includes(x.role) && typeof x.content === "string")
      : [];
    const messages = [{ role: "system", content: system }, ...safeHistory, { role: "user", content: message.trim().slice(0, 12000) }];
    const response = await fetch(HF_API_URL, {
      method: "POST",
      headers: {
        "Authorization": "Bearer " + HF_TOKEN,
        "Content-Type": "application/json"
      },
      body: JSON.stringify({
        model: HF_MODEL,
        messages,
        max_tokens: Math.max(32, Math.min(768, Number(max_tokens) || 256)),
        temperature: 0.7,
        top_p: 0.9
      }),
      signal: AbortSignal.timeout(90000)
    });
    const data = await response.json().catch(() => ({}));
    if (!response.ok) {
      console.error("HF inference provider error", response.status, JSON.stringify(data).slice(0, 1200));
      return res.status(502).json({ error: "Model provider returned an error.", provider_status: response.status });
    }
    const answer = data?.choices?.[0]?.message?.content;
    if (typeof answer !== "string") {
      return res.status(502).json({ error: "Unexpected model-provider response format." });
    }
    return res.json({ answer, model: HF_MODEL, provider: "Hugging Face Inference Router" });
  } catch (err) {
    console.error("Chat request failed:", err?.stack || err);
    const status = err?.name === "TimeoutError" ? 504 : 500;
    return res.status(status).json({ error: status === 504 ? "Model request timed out." : "Internal server error." });
  }
});

app.listen(PORT, "0.0.0.0", () => console.log("VİZYON Back4App API listening on port " + PORT));
