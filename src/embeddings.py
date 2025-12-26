import google.generativeai as genai
from langchain_community.vectorstores import FAISS
from langchain.embeddings.base import Embeddings
#from src.embeddings import load_vector_store

import numpy as np


class GeminiEmbeddings(Embeddings):
    def __init__(self, api_key):
        genai.configure(api_key=api_key)

    def embed_documents(self, texts):
        return [self._embed(t) for t in texts]

    def embed_query(self, text):
        return self._embed(text)

    def _embed(self, text):
        res = genai.embed_content(
            model="text-embedding-004",
            content=text
        )
        return res["embedding"]


def build_vector_store(texts, api_key):
    embedding_model = GeminiEmbeddings(api_key)
    db = FAISS.from_texts(texts, embedding_model)
    db.save_local("vector_store")
    return db


def load_vector_store(api_key):
    embedding_model = GeminiEmbeddings(api_key)
    db = FAISS.load_local("vector_store", embedding_model)
    return db
