import streamlit as st
from sentence_transformers import SentenceTransformer
import faiss
import numpy as np

# -------------------------------
# Knowledge Base
# -------------------------------

questions = [
    "What is Artificial Intelligence?",
    "What is Machine Learning?",
    "What is Deep Learning?",
    "What is Python?",
    "What is FAISS?",
    "What are Embeddings?",
    "What is Chunking?",
    "What is RAG?"
]

answers = [
    "Artificial Intelligence is the simulation of human intelligence by machines.",
    "Machine Learning is a subset of Artificial Intelligence that enables computers to learn from data.",
    "Deep Learning is a subset of Machine Learning that uses neural networks.",
    "Python is a popular programming language used in AI, Machine Learning, and Web Development.",
    "FAISS is a library for fast similarity search using vector embeddings.",
    "Embeddings convert text into numerical vectors that represent the meaning of text.",
    "Chunking divides large documents into smaller pieces for efficient processing.",
    "RAG stands for Retrieval-Augmented Generation. It retrieves relevant information before generating an answer."
]

# -------------------------------
# Load Embedding Model
# -------------------------------

@st.cache_resource
def load_model():
    return SentenceTransformer("all-MiniLM-L6-v2")

model = load_model()

# -------------------------------
# Create FAISS Index
# -------------------------------

question_embeddings = model.encode(questions)

dimension = question_embeddings.shape[1]

index = faiss.IndexFlatL2(dimension)

index.add(np.array(question_embeddings))

# -------------------------------
# Streamlit UI
# -------------------------------

st.title("🤖 Q&A Bot")

st.write("Ask any question related to AI concepts.")

query = st.text_input("Enter your question")

if st.button("Get Answer"):

    if query.strip() == "":
        st.warning("Please enter a question.")
    else:

        query_embedding = model.encode([query])

        distances, indices = index.search(np.array(query_embedding), k=1)

        answer = answers[indices[0][0]]

        st.success("Answer")

        st.write(answer)
