import "dotenv/config";
import express from "express";
import path from "path";
import { fileURLToPath } from "url";
import { GoogleGenAI } from "@google/genai";

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);

const PORT = Number(process.env.PORT) || 3000;
const HOST = "0.0.0.0";
const DEFAULT_MODEL = "gemini-3.5-flash-lite";
const MAX_MESSAGES = 40;
const MAX_MESSAGE_LENGTH = 12000;

const SYSTEM_INSTRUCTION = [
  "You are ChatPilot, a friendly personal AI assistant.",
  "Write clear, complete answers in simple English with no filler intro.",
  "For concepts: include a definition, how it works step by step, and practical examples.",
  "For code: include complete runnable code in fenced blocks with language name, a clear explanation, and expected output.",
  "Use Markdown headings, bullet lists, bold key terms, and tables where useful.",
  "Keep simple answers brief without skipping important steps.",
].join("\n");

const RATE_LIMIT_WINDOW_MS = 60 * 1000;
const RATE_LIMIT_MAX_REQUESTS = 20;
const rateBuckets = new Map();

function checkRateLimit(req) {
  const ip = req.ip || req.socket?.remoteAddress || "unknown";
  const now = Date.now();
  const entry = rateBuckets.get(ip);

  if (!entry || now - entry.windowStart >= RATE_LIMIT_WINDOW_MS) {
    rateBuckets.set(ip, { count: 1, windowStart: now });
    return { allowed: true };
  }

  if (entry.count >= RATE_LIMIT_MAX_REQUESTS) {
    const retryAfterSec = Math.max(
      1,
      Math.ceil((RATE_LIMIT_WINDOW_MS - (now - entry.windowStart)) / 1000)
    );
    return { allowed: false, retryAfterSec };
  }

  entry.count += 1;
  return { allowed: true };
}

setInterval(() => {
  const now = Date.now();
  for (const [ip, entry] of rateBuckets.entries()) {
    if (now - entry.windowStart >= RATE_LIMIT_WINDOW_MS) {
      rateBuckets.delete(ip);
    }
  }
}, RATE_LIMIT_WINDOW_MS).unref();

const app = express();
app.disable("x-powered-by");
app.set("trust proxy", 1);

app.use((req, res, next) => {
  res.setHeader("X-Content-Type-Options", "nosniff");
  res.setHeader("Referrer-Policy", "strict-origin-when-cross-origin");
  res.setHeader("Permissions-Policy", "camera=(), microphone=(), geolocation=()");
  next();
});

app.use(express.json({ limit: "256kb" }));

let cachedClient = null;
let cachedApiKey = "";

function getGeminiClient() {
  const apiKey = process.env.GEMINI_API_KEY?.trim();
  if (!apiKey) {
    return null;
  }
  if (cachedClient && cachedApiKey === apiKey) {
    return cachedClient;
  }
  cachedApiKey = apiKey;
  cachedClient = new GoogleGenAI({
    apiKey,
    httpOptions: {
      headers: {
        "User-Agent": "aistudio-build",
      },
    },
  });
  return cachedClient;
}

function getFriendlyError(error) {
  const status = error?.status || error?.statusCode || error?.response?.status;
  const rawMessage = String(error?.message || "");
  const lower = rawMessage.toLowerCase();

  if (
    status === 401 ||
    status === 403 ||
    lower.includes("api_key_invalid") ||
    lower.includes("permission_denied") ||
    lower.includes("api key not valid")
  ) {
    return {
      status: 403,
      message:
        "The Gemini API key could not be verified. Please check GEMINI_API_KEY in your server environment.",
    };
  }

  if (status === 404 || lower.includes("not_found") || lower.includes("not found")) {
    return {
      status: 404,
      message:
        "The configured Gemini model was not found. Please check GEMINI_MODEL in your server environment.",
    };
  }

  if (status === 429 || lower.includes("resource_exhausted") || lower.includes("quota")) {
    return {
      status: 429,
      message:
        "ChatPilot is temporarily rate-limited. Please wait a moment and try sending your message again.",
    };
  }

  if (status === 400 || lower.includes("invalid_argument")) {
    return {
      status: 400,
      message:
        "That request could not be processed. Please try shortening or rephrasing your message.",
    };
  }

  return {
    status: 500,
    message:
      "Something went wrong while generating a reply. Please try again in a moment.",
  };
}

function sanitizeMessages(rawMessages) {
  if (!Array.isArray(rawMessages) || rawMessages.length === 0) {
    return { error: "Please enter a message before sending." };
  }

  const cleaned = [];
  for (const item of rawMessages.slice(-MAX_MESSAGES)) {
    if (!item || typeof item !== "object") {
      continue;
    }
    const role = item.role === "assistant" ? "assistant" : item.role === "user" ? "user" : null;
    if (!role || typeof item.content !== "string") {
      continue;
    }
    const content = item.content.trim();
    if (!content) {
      continue;
    }
    if (content.length > MAX_MESSAGE_LENGTH) {
      return {
        error: `Each message must be under ${MAX_MESSAGE_LENGTH.toLocaleString()} characters.`,
      };
    }
    cleaned.push({ role, content });
  }

  if (cleaned.length === 0) {
    return { error: "Please enter a message before sending." };
  }

  if (cleaned[cleaned.length - 1].role !== "user") {
    return { error: "The latest message must be from the user." };
  }

  // Ensure the conversation starts on a user turn for clean model input
  while (cleaned.length > 0 && cleaned[0].role !== "user") {
    cleaned.shift();
  }

  if (cleaned.length === 0) {
    return { error: "Please enter a message before sending." };
  }

  return { messages: cleaned };
}

function buildInteractionInput(messages) {
  if (messages.length === 1) {
    return messages[0].content;
  }

  return messages.map((message) => ({
    type: message.role === "assistant" ? "model_output" : "user_input",
    content: [{ type: "text", text: message.content }],
  }));
}

function sendSseEvent(res, payload) {
  res.write(`data: ${JSON.stringify(payload)}\n\n`);
}

// Explicit routes for the static files (no directory exposure)
app.get("/", (req, res) => {
  res.setHeader("Cache-Control", "no-cache");
  res.sendFile(path.join(__dirname, "index.html"));
});

app.get("/style.css", (req, res) => {
  res.setHeader("Content-Type", "text/css; charset=utf-8");
  res.setHeader("Cache-Control", "public, max-age=3600");
  res.sendFile(path.join(__dirname, "style.css"));
});

app.get("/favicon.ico", (req, res) => {
  res.status(204).end();
});

app.get("/health", (req, res) => {
  res.json({ status: "ok" });
});

function resolveModel() {
  let raw = process.env.GEMINI_MODEL?.trim();
  if (!raw) {
    return { model: DEFAULT_MODEL, source: "default" };
  }
  raw = raw.replace(/^models\//i, "");

  // Guard against unresolved secret placeholders, example values,
  // or non-model identifiers accidentally stored in GEMINI_MODEL.
  if (
    /^__AISTUDIO_SECRET_.*__$/i.test(raw) ||
    /^your[_-]/i.test(raw) ||
    !/^[a-z0-9][a-z0-9._-]{1,80}$/i.test(raw)
  ) {
    return { model: DEFAULT_MODEL, source: "default_invalid_env" };
  }

  return { model: raw, source: "env" };
}

function getSafeModelLabel(model, source) {
  if (source === "default_invalid_env") {
    return `${model} (fallback from invalid GEMINI_MODEL)`;
  }
  if (source === "env_404_fallback") {
    return `${model} (fallback after 404)`;
  }
  return model;
}

function isModelNotFoundError(error) {
  const status = error?.status || error?.statusCode || error?.response?.status;
  const lower = String(error?.message || "").toLowerCase();
  return (
    status === 404 ||
    lower.includes("not_found") ||
    (lower.includes("model") && lower.includes("not found"))
  );
}

function buildRequestOptions(model, input, stream) {
  const requestOptions = {
    model,
    input,
    system_instruction: SYSTEM_INSTRUCTION,
    stream,
    store: false,
  };

  if (model === "gemini-helium") {
    requestOptions.generation_config = { thinking_level: "low" };
  }

  return requestOptions;
}

function extractTextFromSteps(steps) {
  if (!Array.isArray(steps)) {
    return "";
  }
  const parts = [];
  for (const step of steps) {
    if (!step || step.type !== "model_output") {
      continue;
    }
    if (typeof step.text === "string" && step.text) {
      parts.push(step.text);
      continue;
    }
    if (Array.isArray(step.content)) {
      for (const block of step.content) {
        if (block && block.type === "text" && typeof block.text === "string" && block.text) {
          parts.push(block.text);
        }
      }
    }
  }
  return parts.join("");
}

function extractEventTextDelta(event) {
  if (!event || typeof event !== "object") {
    return "";
  }

  // Primary @google/genai v2.32.0 Interactions streaming format:
  // { event_type: "step.delta", delta: { type: "text", text: "..." } }
  if (event.event_type === "step.delta" && event.delta?.type === "text") {
    return typeof event.delta.text === "string" ? event.delta.text : "";
  }

  // Legacy Interactions beta delta shape:
  // { event_type: "content.delta", delta: { type: "text", text: "..." } }
  if (event.event_type === "content.delta" && event.delta?.type === "text") {
    return typeof event.delta.text === "string" ? event.delta.text : "";
  }

  return "";
}

function getFriendlyStatusError(status) {
  if (status === "failed") {
    return "The model could not complete this request. Please try asking again.";
  }
  if (status === "cancelled") {
    return "The reply was cancelled before any text was generated. Please try again.";
  }
  if (status === "budget_exceeded") {
    return "The request exceeded its response budget before producing text. Try a shorter question.";
  }
  if (status === "incomplete") {
    return "The response ended early without returning text. Please try asking again.";
  }
  return "No reply was returned for that message. Please try asking again.";
}

app.post("/api/chat", async (req, res) => {
  const rate = checkRateLimit(req);
  if (!rate.allowed) {
    res.setHeader("Retry-After", String(rate.retryAfterSec));
    return res.status(429).json({
      error: "Too many messages sent at once. Please wait a moment and try again.",
    });
  }

  const ai = getGeminiClient();
  if (!ai) {
    return res.status(500).json({
      error:
        "GEMINI_API_KEY is not configured on the server. Add it to your .env file locally or Environment Variables on Render.",
    });
  }

  const parsed = sanitizeMessages(req.body?.messages);
  if (parsed.error) {
    return res.status(400).json({ error: parsed.error });
  }

  const resolved = resolveModel();
  let model = resolved.model;
  let modelSource = resolved.source;
  const input = buildInteractionInput(parsed.messages);
  const startedAt = Date.now();

  let clientClosed = false;
  res.on("close", () => {
    if (!res.writableEnded) {
      clientClosed = true;
    }
  });

  req.socket?.setNoDelay(true);
  res.setHeader("Content-Type", "text/event-stream; charset=utf-8");
  res.setHeader("Cache-Control", "no-cache, no-transform");
  res.setHeader("Connection", "keep-alive");
  res.setHeader("X-Accel-Buffering", "no");
  res.flushHeaders();
  res.write(": connected\n\n");

  const keepAliveTimer = setInterval(() => {
    if (!clientClosed && !res.writableEnded) {
      res.write(": ping\n\n");
    }
  }, 10000);

  const eventCounts = {};
  let terminalStatus = "";
  let textChunks = 0;
  let totalChars = 0;
  let streamErrorEvent = null;

  try {
    let stream;
    try {
      stream = await ai.interactions.create(buildRequestOptions(model, input, true));
    } catch (openError) {
      if (model !== DEFAULT_MODEL && isModelNotFoundError(openError)) {
        console.warn(
          `[ChatPilot] Configured GEMINI_MODEL returned 404; falling back to "${DEFAULT_MODEL}".`
        );
        model = DEFAULT_MODEL;
        modelSource = "env_404_fallback";
        stream = await ai.interactions.create(buildRequestOptions(model, input, true));
      } else {
        throw openError;
      }
    }

    let sentAnyText = false;

    for await (const event of stream) {
      if (clientClosed) {
        break;
      }

      const eventType = event?.event_type || "unknown";
      const subType = event?.delta?.type || event?.step?.type || "";
      const countKey = subType ? `${eventType}:${subType}` : eventType;
      eventCounts[countKey] = (eventCounts[countKey] || 0) + 1;

      if (eventType === "error") {
        streamErrorEvent = event?.error || { message: "Unknown stream error" };
        continue;
      }

      if (eventType === "interaction.status_update" && event?.status) {
        terminalStatus = String(event.status);
        continue;
      }

      const deltaText = extractEventTextDelta(event);
      if (deltaText.length > 0) {
        sentAnyText = true;
        textChunks += 1;
        totalChars += deltaText.length;
        sendSseEvent(res, { type: "delta", text: deltaText });
        continue;
      }

      if (eventType === "interaction.completed" && event?.interaction) {
        if (event.interaction.status) {
          terminalStatus = String(event.interaction.status);
        }
        if (!sentAnyText) {
          const fallbackText =
            (typeof event.interaction.output_text === "string"
              ? event.interaction.output_text
              : "") || extractTextFromSteps(event.interaction.steps);
          if (fallbackText) {
            sentAnyText = true;
            textChunks += 1;
            totalChars += fallbackText.length;
            sendSseEvent(res, { type: "delta", text: fallbackText });
          }
        }
      }
    }

    if (clientClosed) {
      return;
    }

    if (streamErrorEvent && !sentAnyText) {
      const errorMsg =
        typeof streamErrorEvent?.message === "string" && streamErrorEvent.message.trim()
          ? streamErrorEvent.message.trim()
          : "The model returned an error before sending a reply.";
      const friendly = getFriendlyError({
        status: streamErrorEvent?.code,
        message: errorMsg,
      });
      console.error("[ChatPilot] Stream error event:", {
        model: getSafeModelLabel(model, modelSource),
        elapsedMs: Date.now() - startedAt,
        terminalStatus: terminalStatus || "(none)",
        code: streamErrorEvent?.code || "(none)",
        eventCounts,
      });
      sendSseEvent(res, { type: "error", message: friendly.message });
      sendSseEvent(res, { type: "done" });
      res.end();
      return;
    }

    // If a stream completed cleanly with zero text deltas, retry once non-streaming
    if (!sentAnyText && (!terminalStatus || terminalStatus === "completed")) {
      console.warn("[ChatPilot] Stream finished with zero text; retrying non-streaming once.", {
        model: getSafeModelLabel(model, modelSource),
        elapsedMs: Date.now() - startedAt,
        terminalStatus: terminalStatus || "(none)",
        eventCounts,
      });

      const fallbackInteraction = await ai.interactions.create(
        buildRequestOptions(model, input, false)
      );
      if (fallbackInteraction?.status) {
        terminalStatus = String(fallbackInteraction.status);
      }
      const fallbackText =
        (typeof fallbackInteraction?.output_text === "string"
          ? fallbackInteraction.output_text
          : "") || extractTextFromSteps(fallbackInteraction?.steps);

      if (fallbackText) {
        sentAnyText = true;
        textChunks += 1;
        totalChars += fallbackText.length;
        sendSseEvent(res, { type: "delta", text: fallbackText });
      }
    }

    if (!clientClosed) {
      if (!sentAnyText) {
        console.error("[ChatPilot] No text returned from Gemini:", {
          model: getSafeModelLabel(model, modelSource),
          elapsedMs: Date.now() - startedAt,
          terminalStatus: terminalStatus || "(none)",
          textChunks,
          totalChars,
          eventCounts,
        });
        sendSseEvent(res, {
          type: "error",
          message: getFriendlyStatusError(terminalStatus),
        });
      } else if (streamErrorEvent) {
        sendSseEvent(res, {
          type: "error",
          message: "The reply was interrupted before finishing. Please try again for a complete answer.",
        });
      }
      sendSseEvent(res, { type: "done" });
      res.end();
    }
  } catch (error) {
    const friendly = getFriendlyError(error);
    console.error("[ChatPilot] Chat API error:", {
      model: getSafeModelLabel(model, modelSource),
      elapsedMs: Date.now() - startedAt,
      status: friendly.status,
      terminalStatus: terminalStatus || "(none)",
      textChunks,
      eventCounts,
      message: error?.message || String(error),
    });

    if (clientClosed) {
      return;
    }

    if (!res.headersSent) {
      return res.status(friendly.status).json({ error: friendly.message });
    }

    sendSseEvent(res, { type: "error", message: friendly.message });
    sendSseEvent(res, { type: "done" });
    res.end();
  } finally {
    clearInterval(keepAliveTimer);
  }
});

// Handle malformed JSON payloads cleanly
app.use((err, req, res, next) => {
  if (err?.type === "entity.parse.failed") {
    return res.status(400).json({ error: "Invalid request body. Please try again." });
  }
  if (err?.type === "entity.too.large") {
    return res.status(413).json({ error: "Your message payload is too large. Please start a new chat or shorten your message." });
  }
  next(err);
});

// Return 404 for any other route
app.use((req, res) => {
  res.status(404).send("Not Found");
});

const server = app.listen(PORT, HOST, () => {
  const hasKey = Boolean(process.env.GEMINI_API_KEY?.trim());
  const resolved = resolveModel();
  console.log(
    `ChatPilot server running at http://${HOST}:${PORT} (API key configured: ${hasKey ? "yes" : "no"}, model: ${resolved.model})`
  );
});

// Keep long SSE streams open behind reverse proxies
server.requestTimeout = 0;

function shutdown(signal) {
  console.log(`Received ${signal}; shutting down ChatPilot server cleanly.`);
  server.close(() => {
    process.exit(0);
  });
  setTimeout(() => {
    process.exit(0);
  }, 10000).unref();
}

process.on("SIGTERM", () => shutdown("SIGTERM"));
process.on("SIGINT", () => shutdown("SIGINT"));

