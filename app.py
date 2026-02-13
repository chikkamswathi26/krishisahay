import streamlit as st
import numpy as np
import faiss
import os
from sentence_transformers import SentenceTransformer
import google.generativeai as genai

# ------------------------------
# PAGE CONFIG
# ------------------------------
st.set_page_config(page_title="Krishi Sahay 🌾", layout="wide")

st.title("🌾 Krishi Sahay")
st.subheader("Generative AI-Powered Agricultural Query Resolution System")

# ------------------------------
# API KEY CONFIGURATION (HARDCODED)
# ------------------------------
GOOGLE_API_KEY = "AIzaSyBCi2qENvAw42gCX56hpD9DPq7hRo1WVu4"  # <-- Put your API key here

if not GOOGLE_API_KEY:
    st.error("Google API Key not configured.")
    st.stop()

genai.configure(api_key=GOOGLE_API_KEY)

# ------------------------------
# SAMPLE AGRICULTURE DATA
# ------------------------------
data = [
    {"question": "How to control aphids in mustard?",
     "answer": "Spray neem oil 5ml per liter or use Imidacloprid 17.8% SL."},

    {"question": "How to treat blight disease in potatoes?",
     "answer": "Apply Mancozeb 75% WP at recommended dosage."},

    {"question": "What fertilizer during flowering in wheat?",
     "answer": "Apply Potassium-rich fertilizer during flowering stage."},

    {"question": "How to apply for PM Kisan Samman Nidhi?",
     "answer": "Visit official PM Kisan portal and register with Aadhaar number."},

    {"question": "How to prevent whitefly in cotton?",
     "answer": "Use yellow sticky traps and spray Thiamethoxam."}
]

# ------------------------------
# LOAD EMBEDDING MODEL
# ------------------------------
@st.cache_resource
def load_model():
    return SentenceTransformer("all-MiniLM-L6-v2")

model = load_model()

# ------------------------------
# CREATE FAISS INDEX
# ------------------------------
@st.cache_resource
def create_faiss_index(data):
    texts = [item["question"] for item in data]
    embeddings = model.encode(texts)
    dimension = embeddings.shape[1]

    index = faiss.IndexFlatL2(dimension)
    index.add(np.array(embeddings))

    return index

index = create_faiss_index(data)

# ------------------------------
# OFFLINE SEARCH FUNCTION
# ------------------------------
def search_query(query, top_k=2):
    query_vector = model.encode([query])
    distances, indices = index.search(np.array(query_vector), top_k)

    results = []
    for idx in indices[0]:
        results.append(data[idx]["answer"])

    return results

# ------------------------------
# GEMINI RESPONSE FUNCTION
# ------------------------------
def get_gemini_response(query, context):
    try:
        model_gemini = genai.GenerativeModel("gemini-1.5-flash")

        prompt = f"""
You are an agricultural expert assistant.

Context:
{context}

User Question:
{query}

Provide a simple and clear answer suitable for farmers.
"""

        response = model_gemini.generate_content(prompt)
        return response.text

    except Exception as e:
        return f"Error in Gemini API: {str(e)}"

# ------------------------------
# USER INPUT
# ------------------------------
query = st.text_input("Ask your agricultural question here:")

mode = st.radio(
    "Select Mode",
    ["Offline Mode (FAISS Only)", "Online Mode (Gemini + FAISS)"]
)

# ------------------------------
# PROCESS QUERY
# ------------------------------
if st.button("Get Answer"):

    if query.strip() == "":
        st.warning("Please enter a question.")
    else:
        with st.spinner("Processing..."):

            offline_results = search_query(query)
            context = "\n".join(offline_results)

            st.markdown("### 📌 Offline Answer (Knowledge Retrieval)")
            for ans in offline_results:
                st.write("•", ans)

            if mode == "Online Mode (Gemini + FAISS)":
                st.markdown("### 🤖 AI Generated Answer (Gemini)")
                gemini_answer = get_gemini_response(query, context)
                st.success(gemini_answer)
