const fileInput = document.getElementById("fileInput");
const fileNamePreview = document.getElementById("fileNamePreview");
const uploadBtn = document.getElementById("uploadBtn");
const uploadStatus = document.getElementById("uploadStatus");
const filesList = document.getElementById("filesList");
const queryInput = document.getElementById("queryInput");
const sendBtn = document.getElementById("sendBtn");
const clearChatBtn = document.getElementById("clearChatBtn");
const chatFeed = document.getElementById("chatFeed");
const citationsList = document.getElementById("citationsList");
const sidebarToggleBtn = document.getElementById("sidebarToggleBtn");
const sidebarEdgeToggleBtn = document.getElementById("sidebarEdgeToggleBtn");
const sidebarBackdrop = document.getElementById("sidebarBackdrop");
const layout = document.querySelector(".layout");
let activeAssistantMsg = null;
let sessionId = localStorage.getItem("gemai_session_id") || "";

const WELCOME_TEXT =
  "Welcome. Upload files from the left sidebar and start asking questions.";

function resetComposer() {
  queryInput.value = "";
  queryInput.style.height = "auto";
  queryInput.style.height = `${Math.min(queryInput.scrollHeight, 180)}px`;
}

function updateSessionInfo() {
  const el = document.getElementById("sessionInfo");
  if (!el) return;
  if (!sessionId) {
    el.textContent = "Session: new (saved after first reply)";
    return;
  }
  const s = String(sessionId);
  const short = s.length > 16 ? `${s.slice(0, 10)}…${s.slice(-6)}` : s;
  el.textContent = `Session: ${short}`;
}

function addMessage(role, text = "") {
  const el = document.createElement("div");
  el.className = `msg ${role}`;
  el.textContent = text;
  chatFeed.appendChild(el);
  chatFeed.scrollTop = chatFeed.scrollHeight;
  return el;
}

function setSendingState(isSending) {
  sendBtn.disabled = isSending;
  sendBtn.textContent = isSending ? "Sending..." : "Send";
}

function renderTypingIndicator(targetEl) {
  targetEl.innerHTML = `
    <span class="typingBubble">
      <span class="typingDot"></span>
      <span class="typingDot"></span>
      <span class="typingDot"></span>
    </span>
  `;
}

async function sendQueryStream() {
  const query = queryInput.value.trim();
  if (!query) return;
  resetComposer();
  setSendingState(true);
  addMessage("user", query);
  activeAssistantMsg = addMessage("assistant", "");
  renderTypingIndicator(activeAssistantMsg);
  citationsList.innerHTML = "";
  try {
    const res = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ query, stream: true, session_id: sessionId }),
    });
    if (!res.ok || !res.body) {
      throw new Error(`Request failed (${res.status})`);
    }
    const reader = res.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const chunks = buffer.split("\n\n");
      buffer = chunks.pop();
      for (const c of chunks) {
        if (!c.startsWith("data: ")) continue;
        const payload = JSON.parse(c.replace("data: ", ""));
        if (payload.type === "session") {
          if (payload.session_id) {
            sessionId = payload.session_id;
            localStorage.setItem("gemai_session_id", sessionId);
            updateSessionInfo();
          }
        } else if (payload.type === "token") {
          if (activeAssistantMsg.querySelector(".typingBubble")) {
            activeAssistantMsg.textContent = "";
          }
          activeAssistantMsg.textContent += payload.text;
          chatFeed.scrollTop = chatFeed.scrollHeight;
        } else if (payload.type === "citations") {
          (payload.data || []).forEach((item) => {
            const li = document.createElement("li");
            li.className = "sourceItem";
            li.innerHTML = `
              <div class="sourceTitle">[${item.id}] ${item.file_name}</div>
              <div class="sourceMeta">Sheet: ${item.sheet_name || "N/A"} | Row: ${item.row_index ?? "N/A"} | Score: ${Number(item.score || 0).toFixed(3)}</div>
            `;
            citationsList.appendChild(li);
          });
        }
      }
    }
  } catch (err) {
    activeAssistantMsg.classList.add("error");
    activeAssistantMsg.textContent = `Request failed: ${err.message}`;
  } finally {
    resetComposer();
    updateSessionInfo();
    setSendingState(false);
  }
}

async function hydrateChatFromServer() {
  try {
    const res = await fetch(`/api/chat/history?session_id=${encodeURIComponent(sessionId)}`);
    const data = await res.json();
    if (!res.ok) {
      sessionId = "";
      localStorage.removeItem("gemai_session_id");
      chatFeed.innerHTML = "";
      addMessage("assistant", WELCOME_TEXT);
      updateSessionInfo();
      return;
    }
    if (data.stale || data.ok === false) {
      sessionId = "";
      localStorage.removeItem("gemai_session_id");
      chatFeed.innerHTML = "";
      addMessage("assistant", WELCOME_TEXT);
      updateSessionInfo();
      return;
    }
    const msgs = Array.isArray(data.messages) ? data.messages : [];
    chatFeed.innerHTML = "";
    if (!msgs.length) {
      addMessage("assistant", WELCOME_TEXT);
    } else {
      for (const m of msgs) {
        const role = m.role === "user" ? "user" : "assistant";
        addMessage(role, m.content || "");
      }
    }
    updateSessionInfo();
  } catch (_) {
    chatFeed.innerHTML = "";
    addMessage("assistant", WELCOME_TEXT);
    updateSessionInfo();
  }
}

async function refreshFiles() {
  const res = await fetch("/api/files");
  const data = await res.json();
  filesList.innerHTML = "";
  const files = data.files || [];
  if (!files.length) {
    const li = document.createElement("li");
    li.className = "emptyState";
    li.textContent = "No files uploaded yet.";
    filesList.appendChild(li);
    return;
  }
  files.forEach((f) => {
    const li = document.createElement("li");
    const status = String(f.status || "unknown").toLowerCase();
    const statusClass = ["ready", "processing", "queued", "failed"].includes(status) ? status : "processing";
    li.innerHTML = `
      <div>${f.original_name}</div>
      <span class="statusBadge status-${statusClass}">${status}</span>
    `;
    const del = document.createElement("button");
    del.textContent = "Delete";
    del.className = "deleteBtn";
    del.onclick = async () => {
      await fetch(`/api/files/${f.file_id}`, { method: "DELETE" });
      refreshFiles();
    };
    li.appendChild(del);
    filesList.appendChild(li);
  });
}

uploadBtn.onclick = async () => {
  const file = fileInput.files[0];
  if (!file) return;
  const form = new FormData();
  form.append("file", file);
  uploadStatus.textContent = "Uploading and queueing indexing job...";
  const res = await fetch("/api/files/upload", { method: "POST", body: form });
  const data = await res.json();
  uploadStatus.textContent = `Queued: ${data.job_id}. Status updates automatically.`;
  refreshFiles();
};

sendBtn.onclick = sendQueryStream;
clearChatBtn.onclick = async () => {
  try {
    await fetch("/api/chat/clear", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ session_id: sessionId }),
    });
  } catch (_) {
    // Ignore network error; still clear local view to unblock user.
  }
  chatFeed.innerHTML = "";
  citationsList.innerHTML = "";
  addMessage("assistant", "Chat cleared. Start a new question.");
  updateSessionInfo();
};
sidebarToggleBtn.onclick = () => {
  layout.classList.toggle("sidebarCollapsed");
  layout.classList.remove("sidebarOpen");
};
sidebarEdgeToggleBtn.onclick = () => {
  layout.classList.toggle("sidebarCollapsed");
  layout.classList.add("sidebarOpen");
};
sidebarBackdrop.onclick = () => {
  layout.classList.add("sidebarCollapsed");
  layout.classList.remove("sidebarOpen");
};
fileInput.addEventListener("change", () => {
  fileNamePreview.textContent = fileInput.files[0]?.name || "No file selected";
});
queryInput.addEventListener("input", () => {
  queryInput.style.height = "auto";
  queryInput.style.height = `${Math.min(queryInput.scrollHeight, 180)}px`;
});
queryInput.addEventListener("keydown", (e) => {
  if (e.key === "Enter" && !e.shiftKey) {
    e.preventDefault();
    sendQueryStream();
  }
});
(async () => {
  if (sessionId) {
    await hydrateChatFromServer();
  } else {
    addMessage("assistant", WELCOME_TEXT);
    updateSessionInfo();
  }
  refreshFiles();
})();
setInterval(refreshFiles, 5000);

