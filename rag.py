import hashlib
import json
import os

import numpy as np
from dotenv import load_dotenv
from google import genai
from google.genai import types

load_dotenv()
gemini = genai.Client(api_key=os.environ["GEMINI_API_KEY"])

POLICY_FOLDER = "policies"
CACHE_FILE = "embeddings_cache.json"
EMBED_MODEL = "gemini-embedding-001"
EMBED_DIM = 768


# ---------- Step 3: chunking ----------
def chunk_text(text: str, source: str) -> list:
    """Split one policy file into chunks (one per paragraph)."""
    paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]

    title = paragraphs[0]
    chunks = []
    for paragraph in paragraphs[1:]:
        chunks.append({"source": source, "text": f"{title} - {paragraph}"})
    return chunks


def load_all_chunks() -> list:
    """Read every .txt file in the policies folder and chunk it."""
    all_chunks = []
    for filename in sorted(os.listdir(POLICY_FOLDER)):
        if filename.endswith(".txt"):
            path = os.path.join(POLICY_FOLDER, filename)
            with open(path, "r", encoding="utf-8") as f:
                text = f.read()
            all_chunks.extend(chunk_text(text, filename))
    return all_chunks


# ---------- Step 4: embeddings + cache ----------
def hash_text(text: str) -> str:
    """A short fingerprint of the text. Same text = same hash."""
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def embed_texts(texts: list) -> list:
    """Ask Gemini to turn a list of texts into lists of numbers."""
    result = gemini.models.embed_content(
        model=EMBED_MODEL,
        contents=texts,
        config=types.EmbedContentConfig(output_dimensionality=EMBED_DIM),
    )
    return [e.values for e in result.embeddings]


def load_cache() -> dict:
    if os.path.exists(CACHE_FILE):
        with open(CACHE_FILE, "r") as f:
            return json.load(f)
    return {}


def save_cache(cache: dict) -> None:
    with open(CACHE_FILE, "w") as f:
        json.dump(cache, f)


def build_index() -> list:
    """Give every chunk its embedding. Only embed chunks that are not in the cache yet."""
    chunks = load_all_chunks()
    cache = load_cache()

    missing = []
    for chunk in chunks:
        chunk["hash"] = hash_text(chunk["text"])
        if chunk["hash"] not in cache:
            missing.append(chunk)

    if missing:
        vectors = embed_texts([c["text"] for c in missing])
        for chunk, vector in zip(missing, vectors):
            cache[chunk["hash"]] = vector
        save_cache(cache)

    print(f"[index] embedded {len(missing)} new chunks, reused {len(chunks) - len(missing)} from cache")

    for chunk in chunks:
        chunk["embedding"] = cache[chunk["hash"]]
    return chunks


# ---------- Step 5: search ----------
_INDEX = None  # we build the index once and keep it in memory


def get_index() -> list:
    global _INDEX
    if _INDEX is None:
        _INDEX = build_index()
    return _INDEX


def cosine_similarity(a, b) -> float:
    a = np.array(a)
    b = np.array(b)
    return float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b)))


def search_policy_docs(query: str, top_k: int = 3) -> dict:
    """Find the top_k policy chunks most related to the query."""
    index = get_index()
    query_vector = embed_texts([query])[0]

    scored = []
    for chunk in index:
        score = cosine_similarity(query_vector, chunk["embedding"])
        scored.append((score, chunk))

    scored.sort(key=lambda pair: pair[0], reverse=True)  # best first

    results = []
    for score, chunk in scored[:top_k]:
        results.append({
            "source": chunk["source"],
            "text": chunk["text"],
            "score": round(score, 3),
        })
    return {"query": query, "results": results}


if __name__ == "__main__":
    questions = [
        "How long do I have to ask for a refund?",
        "My item arrived broken, can I get my money back?",
        "Do your products come with a warranty?",
    ]
    for q in questions:
        print("=" * 70)
        print("QUESTION:", q)
        found = search_policy_docs(q, top_k=2)
        for r in found["results"]:
            print(f"  score {r['score']} | {r['source']}")
            print(f"  {r['text'][:110]}...")