
const API_URL = "http://127.0.0.1:8000/chat";

const chatForm = document.getElementById("chatForm");
const questionInput = document.getElementById("questionInput");
const chatMessages = document.getElementById("chatMessages");
const sendBtn = document.getElementById("sendBtn");
const newChatBtn = document.getElementById("newChatBtn");


// Display a chat message
function addMessage(text, sender, sources = []) {

    const messageDiv = document.createElement("div");

    messageDiv.className =
        sender === "user"
            ? "message user-message"
            : "message assistant-message";

    const avatar = document.createElement("div");
    avatar.className = "avatar";
    avatar.textContent = sender === "user" ? "U" : "F";

    const content = document.createElement("div");
    content.className = "message-content";

    const paragraph = document.createElement("p");
    paragraph.textContent = text;

    content.appendChild(paragraph);

    // Display source references
    if (sources.length > 0) {

        const sourceDiv = document.createElement("div");
        sourceDiv.className = "sources";

        const heading = document.createElement("strong");
        heading.textContent = "Sources:";

        sourceDiv.appendChild(heading);

        sources.forEach(source => {

            const sourceItem = document.createElement("div");

            sourceItem.textContent =
                `${source.source} - Page ${source.page}`;

            sourceDiv.appendChild(sourceItem);

        });

        content.appendChild(sourceDiv);
    }

    messageDiv.appendChild(avatar);
    messageDiv.appendChild(content);

    chatMessages.appendChild(messageDiv);

    // Automatically scroll to latest message
    chatMessages.scrollTop = chatMessages.scrollHeight;
}


// Show loading message
function showLoading() {

    const loadingDiv = document.createElement("div");

    loadingDiv.className = "message assistant-message";
    loadingDiv.id = "loadingMessage";

    loadingDiv.innerHTML = `
        <div class="avatar">F</div>
        <div class="message-content">
            <p>Thinking...</p>
        </div>
    `;

    chatMessages.appendChild(loadingDiv);

    chatMessages.scrollTop = chatMessages.scrollHeight;
}


// Remove loading message
function removeLoading() {

    const loadingMessage =
        document.getElementById("loadingMessage");

    if (loadingMessage) {
        loadingMessage.remove();
    }
}


// Send question to FastAPI
chatForm.addEventListener("submit", async function(event) {

    event.preventDefault();

    const question = questionInput.value.trim();

    if (!question) {
        return;
    }

    // Display user's question
    addMessage(question, "user");

    questionInput.value = "";

    // Disable send button
    sendBtn.disabled = true;
    sendBtn.textContent = "Sending...";

    showLoading();

    try {

        const response = await fetch(API_URL, {

            method: "POST",

            headers: {
                "Content-Type": "application/json"
            },

            body: JSON.stringify({
                question: question
            })

        });

        if (!response.ok) {
            throw new Error("Unable to get response from server.");
        }

        const result = await response.json();

        removeLoading();

        // Display AI answer and sources
        addMessage(
            result.answer,
            "assistant",
            result.sources
        );

    }

    catch (error) {

        removeLoading();

        addMessage(
            "Sorry, something went wrong. Please check whether the backend server is running.",
            "assistant"
        );

        console.error("API Error:", error);

    }

    finally {

        sendBtn.disabled = false;
        sendBtn.textContent = "Send";

        questionInput.focus();

    }

});


// Start a new chat
newChatBtn.addEventListener("click", function() {

    chatMessages.innerHTML = `
        <div class="message assistant-message">
            <div class="avatar">F</div>

            <div class="message-content">
                <p>
                    Hello! Welcome to FinBase.
                    I'm your virtual assistant.
                    How can I help you today?
                </p>
            </div>
        </div>
    `;

    questionInput.value = "";

});
