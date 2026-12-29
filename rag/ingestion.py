
import os
import json
import csv
from pathlib import Path

from pypdf import PdfReader
from docx import Document

PROJECT_ROOT = Path(__file__).resolve().parent.parent
RAW_FOLDER = PROJECT_ROOT / "documents" / "raw"
OUTPUT_FOLDER = PROJECT_ROOT / "documents" / "processed"

OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)


def read_txt(file_path):
    return file_path.read_text(encoding="utf-8")


def read_pdf(file_path):
    reader = PdfReader(str(file_path))
    pages = []

    for page_number, page in enumerate(reader.pages, start=1):
        text = page.extract_text() or ""
        if text.strip():
            pages.append({
                "page": page_number,
                "text": text
            })

    return pages


def read_docx(file_path):
    document = Document(str(file_path))
    return "\n".join(paragraph.text for paragraph in document.paragraphs if paragraph.text.strip())


def read_csv(file_path):
    rows = []

    with open(file_path, "r", encoding="utf-8-sig", newline="") as file:
        reader = csv.DictReader(file)

        for row_number, row in enumerate(reader, start=1):
            rows.append({
                "row": row_number,
                "text": " | ".join(
                    f"{key}: {value}" for key, value in row.items()
                )
            })

    return rows


def ingest_documents():
    documents = []

    for file_path in RAW_FOLDER.rglob("*"):
        if not file_path.is_file():
            continue

        extension = file_path.suffix.lower()

        try:
            if extension == ".txt":
                documents.append({
                    "source": file_path.name,
                    "type": "txt",
                    "text": read_txt(file_path)
                })

            elif extension == ".pdf":
                for page in read_pdf(file_path):
                    documents.append({
                        "source": file_path.name,
                        "type": "pdf",
                        "page": page["page"],
                        "text": page["text"]
                    })

            elif extension == ".docx":
                documents.append({
                    "source": file_path.name,
                    "type": "docx",
                    "text": read_docx(file_path)
                })

            elif extension == ".csv":
                for row in read_csv(file_path):
                    documents.append({
                        "source": file_path.name,
                        "type": "csv",
                        "row": row["row"],
                        "text": row["text"]
                    })

            print(f"Processed: {file_path.name}")

        except Exception as error:
            print(f"Error reading {file_path.name}: {error}")

    output_file = OUTPUT_FOLDER / "ingested_documents.json"

    with open(output_file, "w", encoding="utf-8") as file:
        json.dump(documents, file, indent=4, ensure_ascii=False)

    print("\nDOCUMENT INGESTION COMPLETED")
    print("Total document records:", len(documents))
    print("Saved to:", output_file)


if __name__ == "__main__":
    ingest_documents()
