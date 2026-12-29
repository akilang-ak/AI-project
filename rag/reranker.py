
from pathlib import Path

from sentence_transformers import CrossEncoder

from rag.hybrid_search import hybrid_search

PROJECT_ROOT = Path(__file__).resolve().parent.parent

MODEL_NAME = "cross-encoder/ms-marco-MiniLM-L-6-v2"


def rerank_results(query, search_results, top_k=5):

    if not search_results:
        return []

    print("\nLoading Cross-Encoder model...")

    model = CrossEncoder(MODEL_NAME)

    pairs = []

    for result in search_results:
        document_text = result["chunk"]["text"]
        pairs.append([query, document_text])

    print("Reranking search results...")

    scores = model.predict(pairs)

    reranked_results = []

    for result, score in zip(search_results, scores):
        reranked_results.append({
            "chunk": result["chunk"],
            "reranker_score": float(score)
        })

    reranked_results.sort(key=lambda item: item["reranker_score"],reverse=True)

    return reranked_results[:top_k]

def main():

    question = "How can customers request a refund?"

    print("\nUSER QUESTION:", question)

    print("\nGetting hybrid search results...")

    search_results = hybrid_search(question, top_k=5)

    print("\nApplying reranker...")

    final_results = rerank_results(question,search_results,top_k=3)

    print("\nRERANKING COMPLETED")

    for index, result in enumerate(final_results, start=1):

        chunk = result["chunk"]

        print("\nRank:", index)
        print("Source:", chunk["source"])
        print("Reranker score:", round(result["reranker_score"], 4))
        print("Text:", chunk["text"][:500])


if __name__ == "__main__":
    main()
