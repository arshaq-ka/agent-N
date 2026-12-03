"use strict";

const API_URL = "http://localhost:8000";
const SESSION_STORAGE_KEY = "yti-frontend-session-id";
const MAX_MESSAGE_LENGTH = 1000;

const messages = document.querySelector("#messages");
const composer = document.querySelector("#composer");
const input = document.querySelector("#message-input");
const sendButton = document.querySelector("#send-button");
const newChatButton = document.querySelector("#new-chat");
const characterCount = document.querySelector("#character-count");
const connectionStatus = document.querySelector("#connection-status");
const connectionLabel = document.querySelector("#connection-label");

let waitingForReply = false;
let sessionId = loadSessionId();

function createSessionId() {
  return crypto.randomUUID();
}

function loadSessionId() {
  let savedSessionId = sessionStorage.getItem(SESSION_STORAGE_KEY);
  if (!savedSessionId) {
    savedSessionId = createSessionId();
    sessionStorage.setItem(SESSION_STORAGE_KEY, savedSessionId);
  }
  return savedSessionId;
}

function setSessionId() {
  sessionId = createSessionId();
  sessionStorage.setItem(SESSION_STORAGE_KEY, sessionId);
}

function scrollToLatest() {
  messages.scrollTop = messages.scrollHeight;
}

function appendText(parent, text) {
  if (!text) {
    return;
  }
  const span = document.createElement("span");
  span.textContent = text;
  parent.appendChild(span);
}

function appendFormattedReply(parent, text) {
  const tokenPattern = /\*\*([^*\n]+)\*\*|https?:\/\/[^\s<>"']+/g;
  let cursor = 0;
  let match;

  while ((match = tokenPattern.exec(text)) !== null) {
    appendText(parent, text.slice(cursor, match.index));
    if (match[1] !== undefined) {
      const strong = document.createElement("strong");
      strong.textContent = match[1];
      parent.appendChild(strong);
    } else {
      let urlText = match[0];
      let trailingText = "";
      while (/[.,!?;:)\]}]$/.test(urlText)) {
        trailingText = urlText.slice(-1) + trailingText;
        urlText = urlText.slice(0, -1);
      }

      try {
        const url = new URL(urlText);
        if (url.protocol === "http:" || url.protocol === "https:") {
          const anchor = document.createElement("a");
          anchor.href = url.href;
          anchor.target = "_blank";
          anchor.rel = "noopener noreferrer";
          anchor.textContent = urlText;
          parent.appendChild(anchor);
        } else {
          appendText(parent, urlText);
        }
      } catch {
        appendText(parent, urlText);
      }
      appendText(parent, trailingText);
    }
    cursor = tokenPattern.lastIndex;
  }

  appendText(parent, text.slice(cursor));
}

function addMessage(text, kind) {
  const bubble = document.createElement("article");
  bubble.classList.add("message", `message-${kind}`);
  bubble.setAttribute("aria-label", kind === "user" ? "Your message" : "Assistant reply");
  if (kind === "assistant") {
    appendFormattedReply(bubble, text);
  } else {
    bubble.textContent = text;
  }
  messages.appendChild(bubble);
  scrollToLatest();
  return bubble;
}

function addWelcomeAndExamples() {
  const welcome = document.createElement("article");
  welcome.classList.add("message", "message-assistant");
  welcome.setAttribute("aria-label", "Assistant reply");
  welcome.textContent = "Hello! I can help you explore YTI programs and facilities.";
  messages.appendChild(welcome);

  const examples = document.createElement("div");
  examples.className = "examples";
  examples.id = "example-questions";
  examples.setAttribute("aria-label", "Example questions");
  [
    "I have a medical device idea, where do I start?",
    "Which scheme gives seed funding?",
    "What manufacturing facilities do you have?",
  ].forEach((question) => {
    const chip = document.createElement("button");
    chip.className = "example-chip";
    chip.type = "button";
    chip.textContent = question;
    chip.setAttribute("aria-label", `Ask: ${question}`);
    chip.addEventListener("click", () => {
      input.value = question;
      updateComposer();
      sendMessage();
    });
    examples.appendChild(chip);
  });
  messages.appendChild(examples);
  scrollToLatest();
}

function hideExamples() {
  document.querySelector("#example-questions")?.remove();
}

function setWaiting(waiting) {
  waitingForReply = waiting;
  input.disabled = waiting;
  sendButton.disabled = waiting || !input.value.trim();
  sendButton.textContent = waiting ? "Sending…" : "Send";
  composer.setAttribute("aria-busy", String(waiting));
}

function updateComposer() {
  characterCount.textContent = `${input.value.length} / ${MAX_MESSAGE_LENGTH}`;
  sendButton.disabled = waitingForReply || !input.value.trim();
}

function addTypingIndicator() {
  const bubble = document.createElement("article");
  bubble.classList.add("message", "message-assistant");
  bubble.setAttribute("role", "status");
  bubble.setAttribute("aria-label", "Assistant is typing");

  const indicator = document.createElement("span");
  indicator.className = "typing-indicator";
  indicator.setAttribute("aria-hidden", "true");
  for (let index = 0; index < 3; index += 1) {
    indicator.appendChild(document.createElement("span"));
  }
  bubble.appendChild(indicator);
  messages.appendChild(bubble);
  scrollToLatest();
  return bubble;
}

function errorMessageFor(error, responseReceived) {
  if (!responseReceived) {
    return "Cannot reach the assistant. Please try again.";
  }
  if (error === "rate-limit") {
    return "Too many requests, please wait a minute and try again.";
  }
  return "Something went wrong. Please try again or contact contact@ytincubator.com.";
}

async function sendMessage() {
  const message = input.value.trim();
  if (!message || waitingForReply || message.length > MAX_MESSAGE_LENGTH) {
    return;
  }

  hideExamples();
  addMessage(message, "user");
  input.value = "";
  updateComposer();
  setWaiting(true);
  const typingBubble = addTypingIndicator();
  let responseReceived = false;
  let error = null;

  try {
    const response = await fetch(`${API_URL.replace(/\/+$/, "")}/chat`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ session_id: sessionId, message }),
    });
    responseReceived = true;
    if (response.status === 429) {
      error = "rate-limit";
      throw new Error("rate-limit");
    }
    if (!response.ok) {
      throw new Error(`HTTP ${response.status}`);
    }

    const data = await response.json();
    if (typeof data.reply !== "string") {
      throw new Error("Invalid chat response");
    }
    typingBubble.remove();
    addMessage(data.reply, "assistant");
  } catch (requestError) {
    error = error || requestError;
    typingBubble.remove();
    addMessage(errorMessageFor(error, responseReceived), "error");
  } finally {
    setWaiting(false);
    updateComposer();
    input.focus();
  }
}

async function checkApiHealth() {
  connectionStatus.dataset.state = "checking";
  connectionLabel.textContent = "Checking connection";
  try {
    const response = await fetch(`${API_URL.replace(/\/+$/, "")}/health`);
    if (!response.ok) {
      throw new Error(`Health check failed: HTTP ${response.status}`);
    }
    const result = await response.json();
    if (result.status !== "ok") {
      throw new Error("Health check returned an unexpected status");
    }
    connectionStatus.dataset.state = "online";
    connectionLabel.textContent = "Assistant online";
  } catch {
    connectionStatus.dataset.state = "offline";
    connectionLabel.textContent = "Assistant unavailable";
  }
}

composer.addEventListener("submit", (event) => {
  event.preventDefault();
  sendMessage();
});

input.addEventListener("input", updateComposer);
input.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    sendMessage();
  }
});

newChatButton.addEventListener("click", () => {
  setSessionId();
  messages.replaceChildren();
  input.value = "";
  setWaiting(false);
  updateComposer();
  addWelcomeAndExamples();
  input.focus();
});

addWelcomeAndExamples();
updateComposer();
checkApiHealth();
