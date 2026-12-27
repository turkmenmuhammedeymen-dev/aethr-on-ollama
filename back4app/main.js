const express = require("express");

const app = express();
app.use(express.json({ limit: "1mb" }));
app.use((req, res, next) => {
  res.setHeader("Access-Control-Allow-Origin", process.env.ALLOWED_ORIGIN || "*");
  res.setHeader("Access-Control-Allow-Methods", "GET,POST,OPTIONS");
  res.setHeader("Access-Control-Allow-Headers", "Content-Type,Authorization");
  if (req.method === "OPTIONS") return res.sendStatus(204);
  next();
});

const PORT = Number(process.env.PORT || 8080);
const HF_TOKEN = process.env.HF_TOKEN || "";
const HF_MODEL = process.env.HF_MODEL || "Qwen/Qwen2.5-1.5B-Instruct";
const VIZYON_SPACE_URL = (process.env.VIZYON_SPACE_URL || "https://vizyon2027-vizyon-ollama.hf.space").replace(/\/$/, "");
const HF_API_URL = process.env.HF_API_URL || "https://router.huggingface.co/v1/chat/completions";

const SYSTEM_PROMPTS = {
  chat: "You are VİZYON, a helpful multilingual AI assistant. Reply in the user's language (Turkish, English, or another language they use). Be accurate, clear, and honest. Never claim to have run code or accessed information you have not.",
  code: "You are VİZYON, a strong programming assistant. Help debug and write secure, correct, maintainable code in common programming languages. Explain root cause and fixes in the user's language. Do not claim code was executed or tested unless it was.",
  visual: "You are VİZYON, a visual-help assistant. This API currently connects to a text model and cannot directly view uploaded images. Help with image descriptions supplied by the user and clearly state this limitation."
};

app.get("/", (_req, res) => {
  res.json({ service: "VİZYON Back4App API", status: "ok", model: HF_MODEL, note: "Model inference is provided remotely; no model weights run in this container." });
});

app.get("/health", (_req, res) => res.status(200).json({ status: "healthy", provider: "VİZYON Ollama HF Space", space: VIZYON_SPACE_URL }));

const requestCounts = new Map();
app.use(["/api/", "/v1/"], (req, res, next) => {
  const key = req.ip || req.socket.remoteAddress || "unknown";
  const now = Date.now();
  let row = requestCounts.get(key);
  if (!row || now - row.start > 60000) row = { start: now, count: 0 };
  row.count += 1; requestCounts.set(key, row);
  if (row.count > 25) return res.status(429).json({ error: "Rate limit reached. Please wait one minute." });
  if (requestCounts.size > 5000) for (const [k, v] of requestCounts) if (now - v.start > 60000) requestCounts.delete(k);
  next();
});

app.get("/api/models", (_req, res) => res.json({ object: "list", data: [{ id: "vizyon-ollama", object: "model", owned_by: "VİZYON", provider: "Hugging Face Space", languages: "multilingual" }] }));

async function chatHandler(req, res) {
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
    const task = mode === "code" ? "Kod yazma / hata ayıklama" : mode === "visual" ? "Görsel hakkında yardım" : "Genel sohbet / çok dilli";
    const safeLimit = Math.max(32, Math.min(192, Number(max_tokens) || 128));
    const response = await fetch(VIZYON_SPACE_URL + "/run/respond", {
      method: "POST",
      headers: Object.assign({ "Content-Type": "application/json" }, HF_TOKEN ? { "Authorization": "Bearer " + HF_TOKEN } : {}),
      body: JSON.stringify({ data: [message.trim().slice(0, 12000), safeHistory, task, safeLimit] }),
      signal: AbortSignal.timeout(90000)
    });
    const data = await response.json().catch(() => ({}));
    if (!response.ok) {
      console.error("VİZYON Space error", response.status, JSON.stringify(data).slice(0, 1200));
      return res.status(502).json({ error: "VİZYON Ollama Space returned an error.", provider_status: response.status });
    }
    const updatedHistory = data?.data?.[1];
    const answer = Array.isArray(updatedHistory) ? updatedHistory.slice().reverse().find(x => x && x.role === "assistant" && typeof x.content === "string")?.content : null;
    if (typeof answer !== "string" || !answer.trim()) {
      return res.status(502).json({ error: "Unexpected VİZYON Space response format." });
    }
    return res.json({ answer, model: "Qwen/Qwen2.5-1.5B-Instruct", provider: "VİZYON Ollama HF Space" });
  } catch (err) {
    console.error("Chat request failed:", err?.stack || err);
    const status = err?.name === "TimeoutError" ? 504 : 500;
    return res.status(status).json({ error: status === 504 ? "Model request timed out." : "Internal server error." });
  }
}

app.post("/api/chat", chatHandler);
app.post("/v1/chat/completions", async (req, res) => {
  const body = req.body || {};
  const messages = Array.isArray(body.messages) ? body.messages : [];
  const lastUser = [...messages].reverse().find(x => x && x.role === "user" && typeof x.content === "string");
  if (!lastUser) return res.status(400).json({ error: { message: "messages must include a user message" } });
  const history = messages.filter(x => x && ["user", "assistant"].includes(x.role) && x !== lastUser && typeof x.content === "string").slice(-8);
  req.body = { message: lastUser.content, history, mode: body.mode || "chat", max_tokens: body.max_tokens || 128 };
  const sendJson = res.json.bind(res);
  res.json = payload => payload && typeof payload.answer === "string"
    ? sendJson({ id: "chatcmpl-vizyon", object: "chat.completion", created: Math.floor(Date.now()/1000), model: body.model || "vizyon-ollama", choices: [{ index: 0, message: { role: "assistant", content: payload.answer }, finish_reason: "stop" }] })
    : sendJson(payload);
  return chatHandler(req, res);
});

app.listen(PORT, "0.0.0.0", () => console.log("VİZYON Back4App API listening on port " + PORT));
