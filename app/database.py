
import json
import pickle
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

PROCESSED_FOLDER = PROJECT_ROOT / "documents" / "processed"

CHUNKS_FILE = PROCESSED_FOLDER / "document_chunks.json"
EMBEDDINGS_FILE = PROCESSED_FOLDER / "document_embeddings.pkl"


def load_chunks():

    if not CHUNKS_FILE.exists():
        raise FileNotFoundError(f"Chunks file not found: {CHUNKS_FILE}")

    with open(CHUNKS_FILE, "r", encoding="utf-8") as file:
        chunks = json.load(file)
    return chunks


def load_embeddings():

    if not EMBEDDINGS_FILE.exists():
        raise FileNotFoundError(f"Embeddings file not found: {EMBEDDINGS_FILE}")

    with open(EMBEDDINGS_FILE, "rb") as file:
        embeddings = pickle.load(file)

    return embeddings


def get_knowledge_base():

    chunks = load_chunks()
    embeddings = load_embeddings()

    print("Knowledge base loaded successfully")
    print("Total chunks:", len(chunks))
    print("Total embeddings:", len(embeddings))

    return {
        "chunks": chunks,
        "embeddings": embeddings
    }


if __name__ == "__main__":
    get_knowledge_base()
