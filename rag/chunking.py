
import json
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent

INPUT_FILE = (PROJECT_ROOT / "documents" / "processed"/ "ingested_documents.json")

OUTPUT_FILE = (PROJECT_ROOT / "documents" / "processed"/ "document_chunks.json")

CHUNK_SIZE = 100
CHUNK_OVERLAP = 20


def split_text(text, chunk_size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    words = text.split()
    chunks = []

    start = 0

    while start < len(words):
        end = start + chunk_size

        chunk_words = words[start:end]
        chunks.append(" ".join(chunk_words))

        if end >= len(words):
            break

        start = end - overlap

    return chunks


def create_chunks():
    if not INPUT_FILE.exists():
        print("ERROR: Ingested documents file not found.")
        return

    with open(INPUT_FILE, "r", encoding="utf-8") as file:
        documents = json.load(file)

    all_chunks = []
    chunk_id = 1

    for document in documents:
        text = document.get("text", "")

        if not text.strip():
            continue

        text_chunks = split_text(text)

        for chunk in text_chunks:
            all_chunks.append({
                "chunk_id": chunk_id,
                "source": document.get("source", "unknown"),
                "type": document.get("type", "unknown"),
                "page": document.get("page"),
                "row": document.get("row"),
                "text": chunk
            })

            chunk_id += 1

    with open(OUTPUT_FILE, "w", encoding="utf-8") as file:
        json.dump(all_chunks, file, indent=4, ensure_ascii=False)

    print("\nDOCUMENT CHUNKING COMPLETED")
    print("Total documents:", len(documents))
    print("Total chunks:", len(all_chunks))
    print("Chunk size:", CHUNK_SIZE, "words")
    print("Chunk overlap:", CHUNK_OVERLAP, "words")
    print("Saved to:", OUTPUT_FILE)


if __name__ == "__main__":
    create_chunks()
