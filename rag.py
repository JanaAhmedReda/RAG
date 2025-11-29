from chromadb import PersistentClient
import google.generativeai as genai
import chromadb.utils.embedding_functions as embedding_functions
from dotenv import load_dotenv
import os

load_dotenv()
api_key = os.getenv("GOOGLE_API_KEY")

# Chroma setup
chroma_client = PersistentClient(path="db/")
google_ef = embedding_functions.GoogleGenerativeAiEmbeddingFunction(
    api_key=api_key,
    model_name="models/text-embedding-004"
)
collection = chroma_client.get_collection(
    name="MedicalGPT",
    embedding_function=google_ef
)

# Gemini setup
genai.configure(api_key=api_key)
model = genai.GenerativeModel("gemini-2.0-flash")


def get_answer(prompt: str) -> str:
    results = collection.query(query_texts=[prompt], n_results=8)
    documents = results["documents"][0]

    context = "\n\n".join(documents)
    full_prompt = f"""
You are helpful in assisting in markdown files.
Use the following context to answer the question.

Context:
{context}

Question:
{prompt}
"""

    response = model.generate_content(full_prompt)
    return response.text.strip()
