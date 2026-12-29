
import json
import pickle
from pathlib import Path

from sentence_transformers import SentenceTransformer

PROJECT_ROOT = Path(__file__).resolve().parent.parent

INPUT_FILE = (PROJECT_ROOT / "documents" / "processed"/ "document_chunks.json")

OUTPUT_FOLDER = PROJECT_ROOT / "documents" / "processed"

MODEL_NAME = "all-MiniLM-L6-v2"


def create_embeddings():
    if not INPUT_FILE.exists():
        print("ERROR: document_chunks.json not found.")
        return

    with open(INPUT_FILE, "r", encoding="utf-8") as file:
        chunks = json.load(file)

    if not chunks:
        print("ERROR: No document chunks found.")
        return

    print("Loading Sentence Transformer model...")

    model = SentenceTransformer(MODEL_NAME)

    texts = [chunk["text"] for chunk in chunks]

    print("Generating embeddings...")

    vectors = model.encode(texts,show_progress_bar=True,normalize_embeddings=True)

    results = []

    for chunk, vector in zip(chunks, vectors):
        results.append({
            "chunk_id": chunk["chunk_id"],
            "source": chunk["source"],
            "type": chunk["type"],
            "page": chunk.get("page"),
            "row": chunk.get("row"),
            "text": chunk["text"],
            "embedding": vector.tolist()
        })

    output_file = OUTPUT_FOLDER / "document_embeddings.pkl"

    with open(output_file, "wb") as file:
        pickle.dump(results, file)

    print("\nEMBEDDING GENERATION COMPLETED")
    print("Total chunks:", len(results))
    print("Embedding dimensions:", len(results[0]["embedding"]))
    print("Model:", MODEL_NAME)
    print("Saved to:", output_file)


if __name__ == "__main__":
    create_embeddings()
