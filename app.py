## RAG Conversation with PDF including Chat History
import streamlit as st
from langchain_classic.chains import create_retrieval_chain, create_history_aware_retriever
from langchain_classic.chains.combine_documents import create_stuff_documents_chain
from langchain_chroma import Chroma
from langchain_community.chat_message_histories import ChatMessageHistory
from langchain_core.chat_history import BaseChatMessageHistory
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables.history import RunnableWithMessageHistory
from langchain_groq import ChatGroq
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader


import os
import hashlib
import uuid
from dotenv import load_dotenv
load_dotenv()

# Only set HF_TOKEN if it exists, so the app still starts without a .env file
hf_token = os.getenv('HF_TOKEN')
if hf_token:
    os.environ['HF_TOKEN'] = hf_token


# Load the embedding model once instead of on every Streamlit rerun
@st.cache_resource
def load_embeddings():
    return HuggingFaceEmbeddings(model="all-MiniLM-L6-v2")


embeddings = load_embeddings()

## Setup streamlit app
st.title('Conversational RAG with PDF upload and Chat History')
st.write("Upload PDF's and chat with its content")

# Input the GroqAPI key
api_key=st.text_input("Enter your Groq API Key: ", type="password")

# Check is Groq API key is provided
if api_key:
    llm = ChatGroq(groq_api_key=api_key, model="openai/gpt-oss-20b")

    # Chat interface
    session_id = st.text_input("Session ID", value="default_session")

    # Statefully manage chat history

    if 'store' not in st.session_state:
        st.session_state.store={}

    uploaded_files = st.file_uploader("Choose a PDF file", type="PDF", accept_multiple_files=True)

    # Process uploaded file
    if uploaded_files:
        # Fingerprint of the uploaded files, so we only re-embed when they change
        files_key = hashlib.sha256(
            b"".join(f.name.encode() + f.getvalue() for f in uploaded_files)
        ).hexdigest()

        if st.session_state.get("files_key") != files_key:
            documents = []
            for uploaded_file in uploaded_files:
                tempPdf = "./temp.pdf"
                with open(tempPdf, "wb") as file:
                    file.write(uploaded_file.getvalue())

                loader = PyPDFLoader(tempPdf)
                docs = loader.load()
                documents.extend(docs)

            # Split and create embeddings for documents
            text_splitter = RecursiveCharacterTextSplitter(chunk_size=5000, chunk_overlap=200)
            splits = text_splitter.split_documents(documents)

            # Drop the previous collection, then build a fresh one so chunks never pile up
            if "vectorstore" in st.session_state:
                st.session_state.vectorstore.delete_collection()
            st.session_state.vectorstore = Chroma.from_documents(
                documents=splits,
                embedding=embeddings,
                collection_name=f"pdf_{uuid.uuid4().hex}",
            )
            st.session_state.files_key = files_key

        retriever = st.session_state.vectorstore.as_retriever()

        contextualize_q_system_prompt = (
            "Given a chat history and the latest user question "
            "which might reference context in the chat history, "
            "formulate a standalone question which can be understood "
            "without the chat history. Do NOT answer the question, "
            "just reformulate it if needed and otherwise return it as is."
        )

        contextualize_q_prompt = ChatPromptTemplate.from_messages(
            [
                ("system", contextualize_q_system_prompt),
                MessagesPlaceholder("chat_history"),
                ("human", "{input}"),
            ]
        )

        history_aware_retriever = create_history_aware_retriever(llm, retriever, contextualize_q_prompt)

        ## Answer Question prompt
        system_prompt = (
            "You are an assistant for question answering tasks. "
            "Use the following pieces of retrieved context to answer "
            "the question. If you don't know the answer, say that you "
            "don't know. Use three sentences maximum and keep the answer concise."
            "\n\n"
            "{context}"
        )

        qa_prompt = ChatPromptTemplate.from_messages(
            [
                ("system", system_prompt),
                MessagesPlaceholder("chat_history"),
                ("human", "{input}"),
            ]
        )

        question_answer_chain = create_stuff_documents_chain(llm, qa_prompt)
        rag_chain = create_retrieval_chain(history_aware_retriever, question_answer_chain)

        def get_session_history(session: str) -> BaseChatMessageHistory:
            if session not in st.session_state.store:
                st.session_state.store[session] = ChatMessageHistory()
            return st.session_state.store[session]

        conversational_rag_chain = RunnableWithMessageHistory(
            rag_chain, get_session_history,
            input_messages_key="input",
            history_messages_key="chat_history",
            output_messages_key="answer"
        )

        user_input = st.text_input("Your question: ")
        if user_input:
            session_history = get_session_history(session_id)
            response = conversational_rag_chain.invoke(
                {'input' : user_input},
                config={
                    "configurable" : {"session_id":session_id}
                },  # creates an entry for session_id in 'store'
            )
            st.write(f"Assistant: {response['answer']}")
            st.write("Chat History:", session_history.messages)

else:
    st.warning("Please enter the Groq API Key")