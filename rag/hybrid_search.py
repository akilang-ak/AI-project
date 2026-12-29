
import json
import pickle
from pathlib import Path

import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

PROJECT_ROOT = Path(__file__).resolve().parent.parent

CHUNKS_FILE = (PROJECT_ROOT / "documents" / "processed"/ "document_chunks.json")

EMBEDDINGS_FILE = (PROJECT_ROOT / "documents" / "processed"/ "document_embeddings.pkl")

MODEL_NAME = "all-MiniLM-L6-v2"


def load_data():
    with open(CHUNKS_FILE, "r", encoding="utf-8") as file:
        chunks = json.load(file)

    with open(EMBEDDINGS_FILE, "rb") as file:
        embedded_chunks = pickle.load(file)

    return chunks, embedded_chunks


def keyword_search(query, chunks, top_k=5):
    if not chunks:
        return []

    tokenized_documents = [
        chunk["text"].lower().split()
        for chunk in chunks
    ]

    bm25 = BM25Okapi(tokenized_documents)

    query_tokens = query.lower().split()
    scores = bm25.get_scores(query_tokens)

    ranked_indices = np.argsort(scores)[::-1][:top_k]

    results = []

    for index in ranked_indices:
        if scores[index] > 0:
            results.append({
                "chunk": chunks[index],
                "score": float(scores[index])
            })

    return results


def vector_search(query, embedded_chunks, model, top_k=5):
    if not embedded_chunks:
        return []

    query_vector = model.encode([query],normalize_embeddings=True)[0]

    results = []

    for item in embedded_chunks:
        document_vector = np.array(item["embedding"])

        similarity = float(np.dot(query_vector, document_vector))

        results.append({
            "chunk": item,
            "score": similarity
        })

    results.sort(key=lambda item: item["score"],reverse=True)

    return results[:top_k]


def hybrid_search(query, top_k=5):
    chunks, embedded_chunks = load_data()

    print("\nLoading embedding model...")
    model = SentenceTransformer(MODEL_NAME)

    print("\nRunning BM25 keyword search...")
    keyword_results = keyword_search(query, chunks, top_k)

    print("Running vector search...")
    semantic_results = vector_search(query, embedded_chunks, model, top_k)

    combined = {}


    for result in keyword_results:
        chunk_id = result["chunk"]["chunk_id"]

        combined.setdefault(chunk_id, {
            "chunk": result["chunk"],
            "bm25_score": 0.0,
            "vector_score": 0.0
        })

        combined[chunk_id]["bm25_score"] = result["score"]

    for result in semantic_results:
        chunk_id = result["chunk"]["chunk_id"]

        combined.setdefault(chunk_id, {
            "chunk": result["chunk"],
            "bm25_score": 0.0,
            "vector_score": 0.0
        })

        combined[chunk_id]["vector_score"] = result["score"]

    final_results = []

    for item in combined.values():
        item["hybrid_score"] = (0.4 * item["bm25_score"]+ 0.6 * item["vector_score"])

        final_results.append(item)

    final_results.sort(key=lambda item: item["hybrid_score"],reverse=True)

    return final_results[:top_k]


if __name__ == "__main__":
    question = "How can customers request a refund?"

    print("\nQUESTION:", question)

    results = hybrid_search(question)

    print("\nHYBRID SEARCH RESULTS")

    for result in results:
        chunk = result["chunk"]

        print("\nSource:", chunk["source"])
        print("Chunk ID:", chunk["chunk_id"])
        print("Score:", round(result["hybrid_score"], 4))
        print("Text:", chunk["text"][:500])
