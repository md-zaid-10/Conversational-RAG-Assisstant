# 🧠 Conversational RAG over PDFs with Chat History

A **Retrieval-Augmented Generation (RAG)** chatbot built with **LangChain**, **Groq (OpenAI GPT-OSS 20B)**, **Chroma**, and **Hugging Face embeddings**, wrapped in a **Streamlit** interface.
Upload one or more PDFs, ask questions, and get short answers grounded in their content. The app remembers the conversation, so follow-ups like *"What about the second one?"* or *"Can you explain that further?"* just work.

---

## 🚀 Features

- 📄 **Chat with Multiple PDFs:** Upload several documents at once and query them together.
- ⚡ **Retrieval-Augmented Generation (RAG):** Combines semantic retrieval with LLM reasoning for context-aware Q&A.
- 🧠 **Contextual Question Rewriting:** A history-aware retriever reformulates each follow-up into a standalone question before searching.
- 💬 **Per-Session Memory:** Each Session ID keeps its own chat history via `ChatMessageHistory` and `RunnableWithMessageHistory`, so you can run separate conversations side by side.
- 🎯 **Grounded, Concise Answers:** The model answers only from the retrieved context, in at most three sentences, and says when it doesn't know.
- 🔍 **Semantic Search with Chroma:** Embeds and retrieves relevant text chunks using `HuggingFaceEmbeddings`.
- ♻️ **Efficient Reruns:** Documents are re-embedded only when the uploaded files change, and the embedding model loads once and is cached.

---

## 🧰 Tech Stack

| Component | Library / Model | Description |
|------------|----------------|--------------|
| **UI** | [Streamlit](https://streamlit.io) | Web interface for uploading PDFs and chatting |
| **Framework** | [LangChain](https://www.langchain.com) | Orchestrates LLM chains and the RAG pipeline (`langchain-classic`, `langchain-core`) |
| **LLM Provider** | [Groq API](https://groq.com) (`openai/gpt-oss-20b`) | High-speed inference for chat completions |
| **Embeddings** | `all-MiniLM-L6-v2` ([Hugging Face](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)) | Creates vector representations of text |
| **Vector Store** | [ChromaDB](https://www.trychroma.com) | Stores and searches embedded document chunks |
| **Data Loading** | `PyPDFLoader` | Reads text from uploaded PDF files |
| **Text Splitting** | `RecursiveCharacterTextSplitter` | Splits documents into overlapping chunks |
| **Prompt Management** | `ChatPromptTemplate` + `MessagesPlaceholder` | Formats system, history and user messages for the LLM |
| **Memory System** | `ChatMessageHistory` + `RunnableWithMessageHistory` | Retains conversation context per session |

---

## ⚙️ Installation & Setup

Follow these steps to install, configure, and run the app on your local machine.

### Prerequisites

- Python 3.10 or later
- A Groq API key (free at [console.groq.com](https://console.groq.com/keys))
- A Hugging Face token (optional; used to download the embedding model)

### Step 1: Clone the Repository

```bash
git clone https://github.com/md-zaid-10/Conversational-RAG-Assisstant.git
cd Conversational-RAG-Assisstant
```

### Step 2: Install Dependencies

```bash
python -m venv venv
source venv/bin/activate   # (Windows: venv\Scripts\activate)
pip install -r requirements.txt
```

### Step 3: Add Your Hugging Face Token

Create a `.env` file in the project root and add:

```bash
HF_TOKEN = "Add your Hugging Face token here"
```

> 🔑 You don't put the Groq API key in `.env`. You enter it in the app, where it's used only for that session.

### Step 4: Run the App

```bash
streamlit run app.py
```

Then open the URL Streamlit prints (usually http://localhost:8501).

### Step 5: Chat with Your PDFs

1. Enter your **Groq API key**.
2. Optionally change the **Session ID** to start a separate conversation.
3. Upload one or more **PDF files**.
4. Ask a question, then ask follow-ups that refer back to earlier answers.

---

## 🧩 How It Works

```mermaid
flowchart LR
    A[PDF upload] --> B[PyPDFLoader]
    B --> C[RecursiveCharacterTextSplitter]
    C --> D[HuggingFace embeddings<br/>all-MiniLM-L6-v2]
    D --> E[(Chroma<br/>vector store)]

    Q[User question] --> H[History-aware retriever]
    M[Chat history] --> H
    H -- standalone question --> E
    E -- relevant chunks --> S[Stuff documents chain<br/>Groq LLM]
    Q --> S
    M --> S
    S --> R[Answer]
    R --> M
```

1. **Document Loading & Splitting:** Uploaded PDFs are loaded with `PyPDFLoader` and split into overlapping chunks with `RecursiveCharacterTextSplitter`.

2. **Embeddings Generation:** Text chunks are embedded into vectors using the `all-MiniLM-L6-v2` sentence-transformer.

3. **Vector Storage:** Embeddings are stored in an in-memory Chroma collection.

4. **Question Contextualization:** `create_history_aware_retriever` uses the LLM to rewrite the latest question into a standalone question based on the chat history.

5. **Retrieval & Response Generation:** The rewritten question fetches the most relevant chunks, and `create_stuff_documents_chain` passes them, the chat history and the question to the LLM to generate a concise, grounded answer.

6. **Conversation Memory:** `RunnableWithMessageHistory` stores each exchange under its Session ID, so the next question has the full context.

---

## 💬 Example Conversation

An illustrative exchange after uploading a research paper:

```text
User: What problem does this paper try to solve?
Bot:  It addresses how to answer questions over long documents without retraining the model.

User: How does it do that?
Bot:  It retrieves the most relevant passages and passes them to the language model as context.

User: What are its limitations?
Bot:  The answers depend on retrieval quality, so missing or poorly split passages can lead to incomplete answers.
```

---

## 📁 Project Structure

```
Conversational-RAG-Assisstant/
├── app.py             # Streamlit app: ingestion, retrieval chain and chat UI
├── requirements.txt   # Python dependencies
├── .env               # Local secrets (not committed)
└── .gitignore
```

---

## 🔮 Possible Improvements

- 💾 Persist the Chroma index to disk so documents don't need to be re-embedded after a restart.
- ⚡ Stream answers token by token and use Streamlit's chat UI components.
- 📑 Show source page numbers alongside each answer.
- 🗄️ Persist chat history in a database instead of in memory.

---
