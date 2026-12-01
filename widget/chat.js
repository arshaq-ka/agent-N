/* Self-contained YTI founder chat bubble. Configure with data-api-url on this script. */
(function () {
  "use strict";

  if (window.__ytiChatWidgetLoaded) {
    return;
  }
  window.__ytiChatWidgetLoaded = true;

  const script = document.currentScript;
  const configuredApiUrl =
    (script && script.dataset.apiUrl) || window.YTI_CHAT_API_URL || window.location.origin;
  const chatEndpoint = `${configuredApiUrl.replace(/\/+$/, "")}/chat`;
  const sessionStorageKey = "yti-founder-chat-session-id";
  let inMemorySessionId = "";

  function createSessionId() {
    if (window.crypto && typeof window.crypto.randomUUID === "function") {
      return window.crypto.randomUUID();
    }
    if (window.crypto && typeof window.crypto.getRandomValues === "function") {
      const values = new Uint8Array(16);
      window.crypto.getRandomValues(values);
      return Array.from(values, (value) => value.toString(16).padStart(2, "0")).join("");
    }
    return `yti-${Date.now()}-${Math.random().toString(36).slice(2)}`;
  }

  function getSessionId() {
    if (inMemorySessionId) {
      return inMemorySessionId;
    }
    try {
      const existing = window.sessionStorage.getItem(sessionStorageKey);
      if (existing) {
        inMemorySessionId = existing;
        return existing;
      }
      inMemorySessionId = createSessionId();
      window.sessionStorage.setItem(sessionStorageKey, inMemorySessionId);
      return inMemorySessionId;
    } catch (error) {
      inMemorySessionId = createSessionId();
      return inMemorySessionId;
    }
  }

  function element(tagName, className, text) {
    const node = document.createElement(tagName);
    if (className) {
      node.className = className;
    }
    if (typeof text === "string") {
      node.textContent = text;
    }
    return node;
  }

  function mountWidget() {
    if (!document.body) {
      return;
    }

    const host = element("div", "yti-chat-host");
    host.setAttribute("aria-live", "off");
    const shadow = host.attachShadow({ mode: "open" });
    const style = element("style");
    style.textContent = `
      :host { all: initial; }
      * { box-sizing: border-box; }
      .yti-launcher {
        position: fixed; right: 24px; bottom: 24px; z-index: 2147483000;
        border: 0; border-radius: 999px; padding: 14px 20px;
        color: #fff; background: #0b625f; font: 600 15px/1.2 system-ui, sans-serif;
        box-shadow: 0 5px 22px rgba(0, 0, 0, .24); cursor: pointer;
      }
      .yti-launcher:hover { background: #084e4b; }
      .yti-panel {
        position: fixed; right: 24px; bottom: 84px; z-index: 2147483000;
        display: flex; flex-direction: column; width: min(380px, calc(100vw - 32px));
        height: min(560px, calc(100vh - 112px)); overflow: hidden;
        border: 1px solid #d5e0df; border-radius: 16px; background: #fff;
        color: #172625; font: 14px/1.5 system-ui, sans-serif;
        box-shadow: 0 12px 40px rgba(0, 0, 0, .22);
      }
      .yti-panel[hidden] { display: none; }
      .yti-header {
        display: flex; align-items: center; justify-content: space-between;
        padding: 14px 16px; color: #fff; background: #0b625f;
      }
      .yti-title { margin: 0; font-size: 16px; font-weight: 650; }
      .yti-close {
        width: 32px; height: 32px; border: 0; border-radius: 8px;
        color: #fff; background: transparent; font: 18px system-ui, sans-serif;
        cursor: pointer;
      }
      .yti-close:hover { background: rgba(255, 255, 255, .16); }
      .yti-messages {
        flex: 1; overflow-y: auto; padding: 16px;
        display: flex; flex-direction: column; gap: 10px;
      }
      .yti-message {
        max-width: 88%; padding: 10px 12px; border-radius: 12px;
        white-space: pre-wrap; overflow-wrap: anywhere;
      }
      .yti-message p { margin: 0; }
      .yti-assistant { align-self: flex-start; background: #eef4f3; }
      .yti-user { align-self: flex-end; color: #fff; background: #0b625f; }
      .yti-error { color: #8d1c16; background: #fff0ef; }
      .yti-typing { color: #526461; font-style: italic; }
      .yti-form { padding: 12px 14px 0; border-top: 1px solid #e4ebea; }
      .yti-compose { display: flex; align-items: flex-end; gap: 8px; }
      .yti-input {
        flex: 1; min-height: 42px; max-height: 110px; resize: vertical;
        padding: 10px 11px; border: 1px solid #b9c9c7; border-radius: 10px;
        color: #172625; background: #fff; font: 14px/1.4 system-ui, sans-serif;
      }
      .yti-input:focus { outline: 2px solid #0b625f; outline-offset: 1px; }
      .yti-send {
        min-height: 42px; padding: 0 14px; border: 0; border-radius: 10px;
        color: #fff; background: #0b625f; font: 600 14px system-ui, sans-serif;
        cursor: pointer;
      }
      .yti-send:disabled, .yti-input:disabled { opacity: .6; cursor: wait; }
      .yti-privacy {
        margin: 8px 0 12px; color: #526461; font: 12px/1.4 system-ui, sans-serif;
      }
      @media (max-width: 480px) {
        .yti-launcher { right: 16px; bottom: 16px; }
        .yti-panel {
          right: 8px; bottom: 76px; width: calc(100vw - 16px);
          height: min(620px, calc(100vh - 92px));
        }
      }
    `;

    const launcher = element("button", "yti-launcher", "Chat with YTI");
    launcher.type = "button";
    launcher.setAttribute("aria-expanded", "false");
    launcher.setAttribute("aria-label", "Open chat with Yenepoya Technology Incubator");

    const panel = element("section", "yti-panel");
    panel.hidden = true;
    panel.setAttribute("role", "dialog");
    panel.setAttribute("aria-label", "Chat with Yenepoya Technology Incubator");

    const header = element("header", "yti-header");
    header.appendChild(element("h2", "yti-title", "YTI Founder Support"));
    const closeButton = element("button", "yti-close", "X");
    closeButton.type = "button";
    closeButton.setAttribute("aria-label", "Close chat");
    header.appendChild(closeButton);

    const messages = element("div", "yti-messages");
    messages.setAttribute("role", "log");
    messages.setAttribute("aria-live", "polite");
    messages.appendChild(
      element("div", "yti-message yti-assistant", "Hello! How can I help with your YTI inquiry?")
    );

    const form = element("form", "yti-form");
    const compose = element("div", "yti-compose");
    const input = element("textarea", "yti-input");
    input.rows = 1;
    input.maxLength = 8000;
    input.placeholder = "Type your message...";
    input.setAttribute("aria-label", "Your message");
    const sendButton = element("button", "yti-send", "Send");
    sendButton.type = "submit";
    compose.append(input, sendButton);
    form.appendChild(compose);
    form.appendChild(
      element(
        "p",
        "yti-privacy",
        "Your details are shared with the YTI team only if you confirm."
      )
    );
    panel.append(header, messages, form);
    shadow.append(style, launcher, panel);
    document.body.appendChild(host);

    function setOpen(open) {
      panel.hidden = !open;
      launcher.setAttribute("aria-expanded", String(open));
      if (open) {
        input.focus();
        messages.scrollTop = messages.scrollHeight;
      }
    }

    function appendMessage(text, kind) {
      const bubble = element("div", `yti-message yti-${kind}`);
      bubble.appendChild(element("p", "", text));
      messages.appendChild(bubble);
      messages.scrollTop = messages.scrollHeight;
      return bubble;
    }

    launcher.addEventListener("click", () => setOpen(panel.hidden));
    closeButton.addEventListener("click", () => setOpen(false));
    input.addEventListener("keydown", (event) => {
      if (event.key === "Enter" && !event.shiftKey) {
        event.preventDefault();
        form.requestSubmit();
      }
    });

    form.addEventListener("submit", async (event) => {
      event.preventDefault();
      const message = input.value.trim();
      if (!message || sendButton.disabled) {
        return;
      }

      appendMessage(message, "user");
      input.value = "";
      input.disabled = true;
      sendButton.disabled = true;
      const typing = appendMessage("YTI is typing...", "assistant yti-typing");
      typing.setAttribute("role", "status");

      let timeoutId;
      const controller = new AbortController();
      try {
        timeoutId = window.setTimeout(() => controller.abort(), 45000);
        const response = await window.fetch(chatEndpoint, {
          method: "POST",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({
            session_id: getSessionId(),
            message,
          }),
          signal: controller.signal,
        });
        const payload = await response.json().catch(() => ({}));
        if (!response.ok) {
          const detail =
            payload && typeof payload.detail === "string" ? ` ${payload.detail}` : "";
          throw new Error(`Chat service error (${response.status}).${detail}`);
        }
        if (!payload || typeof payload.reply !== "string") {
          throw new Error("The chat service returned an invalid response.");
        }
        typing.remove();
        appendMessage(payload.reply, "assistant");
      } catch (error) {
        typing.remove();
        const description =
          error && error.name === "AbortError"
            ? "The request timed out. Please try again."
            : error instanceof Error
              ? error.message
              : "Unable to reach the chat service. Please try again.";
        appendMessage(description, "assistant yti-error");
      } finally {
        window.clearTimeout(timeoutId);
        input.disabled = false;
        sendButton.disabled = false;
        input.focus();
      }
    });
  }

  if (document.body) {
    mountWidget();
  } else {
    document.addEventListener("DOMContentLoaded", mountWidget, { once: true });
  }
})();
