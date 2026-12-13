const chatWidget = document.getElementById("chatWidget");
const chatLauncher = document.getElementById("chatLauncher");
const minimizeChat = document.getElementById("minimizeChat");
const clearChat = document.getElementById("clearChat");
const chatMessages = document.getElementById("chatMessages");
const chatForm = document.getElementById("chatForm");
const messageInput = document.getElementById("messageInput");

const initialHTML = chatMessages.innerHTML;
const STORAGE_KEY = "colombiaComparteChatMinimized";

// La conversación se guarda en sessionStorage para que el bot la recuerde
// aunque la página se recargue. Se borra al cerrar la pestaña o con "Limpiar".
const HISTORY_STORAGE_KEY = "colombiaComparteChatHistory";
const MAX_HISTORY_TURNS = 10;      // intercambios que se envían al servidor
const MAX_STORED_MESSAGES = 60;    // mensajes que se conservan en la sesión
const conversationHistory = loadHistory();

function loadHistory() {
    try {
        const saved = JSON.parse(sessionStorage.getItem(HISTORY_STORAGE_KEY) || "[]");
        return Array.isArray(saved)
            ? saved.filter((m) => m && (m.role === "user" || m.role === "assistant") && typeof m.content === "string")
            : [];
    } catch (error) {
        return [];
    }
}

function saveHistory() {
    if (conversationHistory.length > MAX_STORED_MESSAGES) {
        conversationHistory.splice(0, conversationHistory.length - MAX_STORED_MESSAGES);
    }
    try {
        sessionStorage.setItem(HISTORY_STORAGE_KEY, JSON.stringify(conversationHistory));
    } catch (error) {
        console.warn("No se pudo guardar el historial del chat.", error);
    }
}

function scrollToBottom() {
    chatMessages.scrollTop = chatMessages.scrollHeight;
}

function escapeHTML(text) {
    const div = document.createElement("div");
    div.textContent = text;
    return div.innerHTML;
}

function renderBotMessage(text) {
    marked.use({ breaks: true, gfm: true });
    return marked.parse(text || "");
}

function addSources(row, sources) {
    if (!Array.isArray(sources) || sources.length === 0) return;
    const bubble = row.querySelector(".message-bubble");
    const note = document.createElement("div");
    note.className = "message-sources";
    note.textContent = `Fuente: ${sources.join(" · ")}`;
    bubble.appendChild(note);
}

function addMessage(text, sender = "bot") {
    const row = document.createElement("div");
    row.className = `message-row ${sender === "user" ? "user-row" : "bot-row"}`;

    if (sender === "bot") {
        const avatar = document.createElement("div");
        avatar.className = "mini-avatar";
        avatar.setAttribute("aria-hidden", "true");
        const avatarImg = document.createElement("img");
        avatarImg.src = "/static/img/image.png";
        avatarImg.alt = "Latinoamérica Comparte";
        avatar.appendChild(avatarImg);
        row.appendChild(avatar);
    }

    const bubble = document.createElement("div");
    bubble.className = `message-bubble ${sender === "user" ? "user-bubble" : "bot-bubble"}`;

    if (sender === "bot") {
        bubble.innerHTML = renderBotMessage(text);
    } else {
        bubble.textContent = text;
    }

    row.appendChild(bubble);
    chatMessages.appendChild(row);
    scrollToBottom();

    return row;
}

function addTyping() {
    const oldTyping = document.getElementById("typingIndicator");
    if (oldTyping) oldTyping.remove();

    const row = document.createElement("div");
    row.className = "message-row bot-row";
    row.id = "typingIndicator";

    const avatar = document.createElement("div");
    avatar.className = "mini-avatar";
    avatar.setAttribute("aria-hidden", "true");
    const typingImg = document.createElement("img");
    typingImg.src = "/static/img/logoLatin.png";
    typingImg.alt = "Latinoamérica Comparte";
    avatar.appendChild(typingImg);

    const bubble = document.createElement("div");
    bubble.className = "message-bubble bot-bubble";
    bubble.innerHTML = `<div class="typing" aria-label="El asistente está escribiendo"><span></span><span></span><span></span></div>`;
    row.appendChild(avatar);
    row.appendChild(bubble);
    chatMessages.appendChild(row);
    scrollToBottom();
}

function removeTyping() {
    const typing = document.getElementById("typingIndicator");
    if (typing) typing.remove();
}

function setLoading(isLoading) {
    messageInput.disabled = isLoading;
    chatForm.querySelector("button").disabled = isLoading;
}

function minimizeWidget() {
    chatWidget.classList.add("minimized");
    chatLauncher.classList.remove("hidden");
    localStorage.setItem(STORAGE_KEY, "true");
}

function openWidget() {
    chatWidget.classList.remove("minimized");
    chatLauncher.classList.add("hidden");
    localStorage.setItem(STORAGE_KEY, "false");
    setTimeout(() => messageInput.focus(), 220);
}

async function sendMessage(message) {
    const cleanMessage = message.trim();
    if (!cleanMessage) return;

    if (chatWidget.classList.contains("minimized")) {
        openWidget();
    }

    addMessage(cleanMessage, "user");
    messageInput.value = "";
    setLoading(true);
    addTyping();

    try {
        const historyToSend = conversationHistory
            .slice(-(MAX_HISTORY_TURNS * 2))
            .map(({ role, content }) => ({ role, content }));
        const response = await fetch("/chat", {
            method: "POST",
            headers: {
                "Content-Type": "application/json"
            },
            body: JSON.stringify({ message: cleanMessage, history: historyToSend })
        });

        const data = await response.json();
        removeTyping();

        if (!response.ok) {
            addMessage(data.answer || "Ocurrió un error al procesar la pregunta.", "bot");
        } else {
            const botAnswer = data.answer || "No recibí respuesta del servidor.";
            const botRow = addMessage(botAnswer, "bot");
            addSources(botRow, data.sources);
            conversationHistory.push({ role: "user", content: cleanMessage });
            conversationHistory.push({ role: "assistant", content: botAnswer, sources: data.sources || [] });
            saveHistory();
        }
    } catch (error) {
        removeTyping();
        addMessage("No pude conectarme con el backend. Verifica que Flask esté corriendo.", "bot");
        console.error(error);
    } finally {
        setLoading(false);
        messageInput.focus();
    }
}

chatForm.addEventListener("submit", (event) => {
    event.preventDefault();
    sendMessage(messageInput.value);
});

chatMessages.addEventListener("click", (event) => {
    const button = event.target.closest("button[data-question]");
    if (!button) return;
    sendMessage(button.dataset.question);
});

minimizeChat.addEventListener("click", minimizeWidget);
chatLauncher.addEventListener("click", openWidget);

clearChat.addEventListener("click", () => {
    chatMessages.innerHTML = initialHTML;
    messageInput.value = "";
    conversationHistory.length = 0;
    sessionStorage.removeItem(HISTORY_STORAGE_KEY);
    messageInput.focus();
    scrollToBottom();
});

function restoreWidgetState() {
    const minimized = localStorage.getItem(STORAGE_KEY) === "true";

    if (minimized) {
        chatWidget.classList.add("minimized");
        chatLauncher.classList.remove("hidden");
    } else {
        chatWidget.classList.remove("minimized");
        chatLauncher.classList.add("hidden");
    }
}

function restoreConversation() {
    conversationHistory.forEach((message) => {
        if (message.role === "user") {
            addMessage(message.content, "user");
        } else {
            const row = addMessage(message.content, "bot");
            addSources(row, message.sources);
        }
    });
}

restoreWidgetState();
restoreConversation();
scrollToBottom();
