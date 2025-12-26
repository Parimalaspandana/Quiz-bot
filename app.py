import os
import streamlit as st
import google.generativeai as genai
from PyPDF2 import PdfReader
#from src import rag_chatbot
from langchain_community.vectorstores import FAISS
from langchain.embeddings.base import Embeddings

# ------------------------------
# EMBEDDINGS (Gemini)
# ------------------------------
class GeminiEmbeddings(Embeddings):
    def __init__(self, api_key):
        genai.configure(api_key=api_key)

    def embed_documents(self, texts):
        return [self._embed(t) for t in texts]

    def embed_query(self, text):
        return self._embed(text)

    def _embed(self, text):
        response = genai.embed_content(
            model="text-embedding-004",
            content=text
        )
        return response["embedding"]

# ------------------------------
# PDF LOADING
# ------------------------------
def load_pdfs(folder_path="documents"):
    docs = []
    for filename in os.listdir(folder_path):
        if filename.endswith(".pdf"):
            reader = PdfReader(os.path.join(folder_path, filename))
            text = ""
            for page in reader.pages:
                content = page.extract_text() or ""
                text += content + "\n"
            docs.append(text)
    return docs

# ------------------------------
# TEXT CHUNKING
# ------------------------------
def split_text(text, chunk_size=800, chunk_overlap=200):
    chunks = []
    start = 0
    while start < len(text):
        chunks.append(text[start:start + chunk_size])
        start += (chunk_size - chunk_overlap)
    return chunks

# ------------------------------
# VECTOR STORE
# ------------------------------
def build_vector_store(texts, api_key):
    embeddings = GeminiEmbeddings(api_key)
    db = FAISS.from_texts(texts, embeddings)
    db.save_local("vector_store")
    return db

def load_vector_store(api_key):
    embeddings = GeminiEmbeddings(api_key)
    db = FAISS.load_local(
        "vector_store",
        embeddings,
        allow_dangerous_deserialization=True
    )
    return db

# ------------------------------
# QUESTION GENERATOR BOT
# ------------------------------
def generate_question(model, context):
    prompt = f"""
Generate ONE quiz question based ONLY on this content:

{context}

Rules:
- Only 1 question
- Keep it simple
- No explanation
"""
    response = model.generate_content(prompt)
    return response.text.strip()

def check_answer(model, question, user_answer, context):
    prompt = f"""
Question: {question}
User Answer: {user_answer}

Context:
{context}

Evaluate the answer based ONLY on the context.
Respond with:
1. "Correct!" 
OR
2. "Incorrect." + the correct answer.
"""
    response = model.generate_content(prompt)
    return response.text.strip()

# ------------------------------
# STREAMLIT UI
# ------------------------------
st.title("📚 AI Quiz Bot from PDF (Gemini + FAISS)")

API_KEY = st.text_input("Enter your Gemini API Key:", type="password")

if API_KEY:
    genai.configure(api_key=API_KEY)

    # Automatically pick first model that supports generateContent
    available_models = genai.list_models()
    model_name = None
    for m in available_models:
        if "generateContent" in m.supported_generation_methods:
            model_name = m.name
            break

    if model_name is None:
        st.error("No model supports generateContent with your API key.")
    else:
        st.info(f"Using model: {model_name}")
        model = genai.GenerativeModel(model_name)

uploaded = st.file_uploader("Upload a PDF", type=["pdf"])

if uploaded and API_KEY and model:
    os.makedirs("documents", exist_ok=True)

    with open(f"documents/{uploaded.name}", "wb") as f:
        f.write(uploaded.getbuffer())

    st.success("PDF uploaded! Processing...")

    texts = load_pdfs("documents")
    chunks = []
    for txt in texts:
        chunks.extend(split_text(txt))

    db = build_vector_store(chunks, API_KEY)
    st.success("PDF processed! Click below to start quiz.")

    if st.button("Start Quiz"):
        st.session_state.quiz_started = True

# ------------------------------
# QUIZ MODE
# ------------------------------
if st.session_state.get("quiz_started", False) and API_KEY and model:

    st.subheader("🧠 Quiz Mode")

    db = load_vector_store(API_KEY)
    retriever = db.as_retriever(search_kwargs={"k": 3})

    # Generate first question
    if "current_question" not in st.session_state:
        # ✅ FIX: pull actual chunks from the PDF instead of using "generate quiz questions"
        docs = retriever.get_relevant_documents("quiz")  # you can change "quiz" to any keyword
        context = "\n".join([d.page_content for d in docs])
        st.session_state.context = context

        # Debug preview to confirm context is from your PDF
        st.write("### Debug Context Preview:")
        st.write(st.session_state.context[:500])  # show first 500 chars

        # Generate the first question based on real PDF context
        st.session_state.current_question = generate_question(model, context)

    st.write("### ❓ Question:")
    st.write(st.session_state.current_question)

    answer = st.text_input("Your Answer:")

    if st.button("Submit Answer"):
        result = check_answer(
            model,
            st.session_state.current_question,
            answer,
            st.session_state.context
        )

        st.success(result)

        # Generate next question from the same context
        st.session_state.current_question = generate_question(
            model,
            st.session_state.context
        )

        st.rerun()
        
        
        
        
        #Set-ExecutionPolicy -ExecutionPolicy Bypass -Scope Process
