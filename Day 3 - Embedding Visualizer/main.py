import os 
from pathlib import Path

import numpy as np
from dotenv import load_dotenv
from google import genai
from google.genai import types

# 1. Setup and authentication
env_path = Path(__file__).resolve().parent.parent / ".env"
load_dotenv(dotenv_path=env_path)
api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    raise ValueError("GEMINI_API_KEY not found in environment variables. Please set it in the .env file.")

client = genai.Client(api_key=api_key)

EMBEDDING_MODEL = "gemini-embedding-001"
DIMENSIONS = 768
"""
dimensions = 3 = "rupee" , "recipe" , "refund" , 
txt1 = "money"
txt2 = "tomato"

vector embedding(txt1) = [0.9 , 0.0 , 0.8]
vector embedding(txt2) = [0.1, 0.9 , 0.1]



"""


# 2. EMBEDDING FUNCTION(txt -> numbers)
def get_embeddings(texts: list[str]) -> np.ndarray:
    response = client.models.embed_content(
        model=EMBEDDING_MODEL,
        contents=texts,
        config=types.EmbedContentConfig(
            task_type="SEMANTIC_SIMILARITY",
            output_dimensionality=DIMENSIONS,
        ),
    )
    return np.array([emb.values for emb in response.embeddings], dtype=np.float64)

# 3. VECTOR MATH FROM SCRATCH
def dot_product(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.dot(a, b))

def vector_norm(a: np.ndarray) -> float:
    # magnitude of a vector is the square root of the sum of the squares of its components
    return float(np.linalg.norm(a)) # means sqrt(sum(a_i^2))

def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    denominator = vector_norm(a) * vector_norm(b)
    if denominator == 0:
        return 0.0
    return dot_product(a, b) / denominator

def make_bar(score: float, width: int = 20) -> str:
    clamped = max(0.0, min(1.0, score))  # Clamp score between 0 and 1
    filled = int(round(clamped * width)) # Number of filled segments in the bar
    return "#" * filled + "-" * (width - filled) # Create the bar with filled and empty segments

# 4. SAMPLE SENTENCES (Notice different words with similar meanings!)
documents = [
    ("Refund",    "Customers can request a full refund within 14 days of purchase."),
    ("MoneyBack", "How do I get my money back for an item I bought last week?"),
    ("Digital",   "Digital downloads are non-refundable once accessed."),
    ("Hours",     "Customer support is open Monday to Friday, 9 AM to 6 PM."),
    ("Recipe",    "Simmer tomatoes with garlic and basil for twenty minutes."),
]

if __name__ == "__main__":
    print("=== Day 3: Embedding Visualizer ===\n")

    labels = [label for label, _ in documents]
    texts = [text for _, text in documents]

    print(f"Fetching {DIMENSIONS}-D embeddings using '{EMBEDDING_MODEL}'...")
    vectors = get_embeddings(texts)

    # A. Inspect what an embedding actually looks like
    print(f"\nMatrix shape: {vectors.shape}  (5 sentences x {DIMENSIONS} dimensions)")
    preview = np.round(vectors[0][:6], 4)
    print(f"First 6 numbers of '{labels[0]}': {preview} ...")
    print(f"Vector lengths ||v||: {[round(vector_norm(v), 4) for v in vectors]}")

    # B. Compare every sentence against the first sentence ("Refund")
    print(f"\n--- Similarity Compared to '{labels[0]}' ---")
    base_vec = vectors[0]
    for label, vec in zip(labels, vectors):
        cos = cosine_similarity(base_vec, vec)
        dot = dot_product(base_vec, vec)
        print(f"{label:<10} | cos: {cos:>6.3f} | dot: {dot:>6.3f} | [{make_bar(cos)}]")

    # C. Full 5x5 Pairwise Cosine Similarity Matrix
    print("\n--- Pairwise Cosine Similarity Matrix ---")
    header = " " * 10 + " ".join(f"{lbl:>9}" for lbl in labels)
    print(header)
    for i, row_label in enumerate(labels):
        scores = " ".join(
            f"{cosine_similarity(vectors[i], vectors[j]):>9.3f}"
            for j in range(len(labels))
        )
        print(f"{row_label:<10}{scores}")

    # D. Try your own live query (Preview of Day 4!)
    print("\n--- Live Semantic Search Test (type 'exit' to quit) ---")
    while True:
        query = input("\nEnter a search query: ").strip()
        if query.lower() in ["exit", "quit"]:
            break
        if not query:
            continue

        query_vec = get_embeddings([query])[0]
        ranked = []
        for (label, text), vec in zip(documents, vectors):
            cos = cosine_similarity(query_vec, vec)
            dot = dot_product(query_vec, vec)
            ranked.append((cos, dot, label, text))

        # Sort highest cosine similarity first
        ranked.sort(key=lambda item: item[0], reverse=True)

        print(f"Query vector length ||q||: {vector_norm(query_vec):.4f}")
        for cos, dot, label, text in ranked:
            print(f"  {cos:.3f} (dot {dot:.3f}) [{make_bar(cos)}] {label}: {text}")

