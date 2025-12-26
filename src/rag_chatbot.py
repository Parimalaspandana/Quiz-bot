import google.generativeai as genai
from src.embeddings import load_vector_store  # FIXED IMPORT

def create_gemini_model(api_key):
    genai.configure(api_key=api_key)
    return genai.GenerativeModel("gemini-1.5-flash")


def ask_gemini(model, question, context):
    prompt = f"""
You are a helpful assistant. Use the provided context to answer.

Context:
{context}

Question:
{question}

Answer using ONLY the context. If the answer isn’t in the context, say:
"I couldn’t find this in the documents."
"""
    response = model.generate_content(prompt)
    return response.text


def create_rag_pipeline(api_key):
    model = create_gemini_model(api_key)
    vector_db = load_vector_store(api_key)
    retriever = vector_db.as_retriever(search_kwargs={"k": 3})

    def answer_question(question, chat_history):
        docs = retriever.get_relevant_documents(question)
        context = "\n\n".join([d.page_content for d in docs])
        answer = ask_gemini(model, question, context)
        return answer, docs

    return answer_question
