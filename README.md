# Conversational RAG over PDFs with Chat History

A Streamlit app for chatting with your own PDF documents. Upload one or more PDFs, ask questions, and get short answers grounded in their content. The app remembers the conversation, so follow-up questions like *"What about the second one?"* or *"Can you explain that further?"* work as expected.

Built with **LangChain**, **Groq** (OpenAI GPT-OSS 20B), **Hugging Face embeddings** and the **Chroma** vector database.

## Features

- **Chat with multiple PDFs.** Upload several documents at once and query them together.
- **History-aware retrieval.** Before searching, an LLM rewrites each follow-up into a standalone question, so retrieval works even when the question depends on earlier turns.
- **Per-session memory.** Each session ID keeps its own chat history, so you can run separate conversations side by side.
- **Grounded, concise answers.** The model answers only from the retrieved context, in at most three sentences, and says when it doesn't know.
- **Efficient reruns.** Documents are embedded only when the uploaded files change, and the embedding model loads once and is cached.

## How it works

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

1. **Ingest.** Uploaded PDFs are loaded with `PyPDFLoader` and split into overlapping chunks with `RecursiveCharacterTextSplitter`.
2. **Embed and index.** Chunks are embedded with the `all-MiniLM-L6-v2` sentence-transformer and stored in an in-memory Chroma collection.
3. **Contextualize.** `create_history_aware_retriever` uses the LLM to rewrite the latest question into a standalone question based on the chat history.
4. **Retrieve and answer.** The rewritten question fetches the most relevant chunks. `create_stuff_documents_chain` passes those chunks, the chat history and the question to the LLM to generate the answer.
5. **Remember.** `RunnableWithMessageHistory` stores each exchange under its session ID, so the next question has the full context.

## Tech stack

| Area | Tools |
| --- | --- |
| UI | Streamlit |
| LLM orchestration | LangChain (`langchain-classic`, `langchain-core`) |
| LLM | Groq API: `openai/gpt-oss-20b` |
| Embeddings | Hugging Face `sentence-transformers/all-MiniLM-L6-v2` |
| Vector store | Chroma |
| Document loading | PyPDF |

## Getting started

### Prerequisites

- Python 3.10 or later
- A Groq API key (free at [console.groq.com](https://console.groq.com/keys))
- A Hugging Face token (optional; used to download the embedding model)

### Installation

```bash
git clone <your-repo-url>
cd 3-RAG_with_Chat_history

python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate

pip install -r requirements.txt
```

### Configuration

Create a `.env` file in the project folder:

```env
HF_TOKEN=your_hugging_face_token
```

You don't put the Groq API key in `.env`. You enter it in the app, where it's used only for that session.

### Run

```bash
streamlit run app.py
```

Then open the URL Streamlit prints (usually http://localhost:8501).

## Usage

1. Enter your Groq API key.
2. Optionally change the **Session ID** to start a separate conversation.
3. Upload one or more PDF files.
4. Ask a question. Then ask follow-ups that refer back to earlier answers.

## Project structure

```
3-RAG_with_Chat_history/
├── app.py             # Streamlit app: ingestion, retrieval chain and chat UI
├── requirements.txt   # Python dependencies
├── .env               # Local secrets (not committed)
└── .gitignore
```

## Possible improvements

- Persist the Chroma index to disk so documents don't need to be re-embedded after a restart.
- Stream answers token by token and use Streamlit's chat UI components.
- Show source page numbers alongside each answer.
- Persist chat history in a database instead of in memory.
