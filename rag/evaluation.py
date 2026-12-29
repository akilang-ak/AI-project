
import json
from pathlib import Path

from reranker import rerank_results
from hybrid_search import hybrid_search

PROJECT_ROOT = Path(__file__).resolve().parent.parent

OUTPUT_FOLDER = PROJECT_ROOT / "outputs" / "evaluations"
OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)

TEST_QUESTIONS = [
    {
        "question": "How can customers request a refund?",
        "expected": "refund within 7 days"
    },
    {
        "question": "How long does standard delivery take?",
        "expected": "3 to 5 business days"
    },
    {
        "question": "What should customers do if they cannot access their account?",
        "expected": "password reset"
    },
    {
        "question": "Which department handles technical issues?",
        "expected": "technical support department"
    },
    {
        "question": "What information is required for a refund?",
        "expected": "order ID"
    }
]


def evaluate_rag():

    results = []
    correct = 0

    print("\nRAG EVALUATION STARTED")
    print("=" * 55)

    for index, test in enumerate(TEST_QUESTIONS, start=1):

        question = test["question"]
        expected = test["expected"].lower()

        print(f"\nTest {index}: {question}")

        try:
            search_results = hybrid_search(question, top_k=5)

            final_results = rerank_results(question,search_results,top_k=3)

            retrieved_text = " ".join(item["chunk"]["text"]for item in final_results).lower()

            passed = expected in retrieved_text

            if passed:
                correct += 1

            results.append({
                "question": question,
                "expected": test["expected"],
                "retrieved_text": retrieved_text,
                "passed": passed
            })

            print("Expected:", test["expected"])
            print("Result:", "PASS" if passed else "FAIL")

        except Exception as error:

            results.append({
                "question": question,
                "expected": test["expected"],
                "retrieved_text": "",
                "passed": False,
                "error": str(error)
            })

            print("ERROR:", error)

    total = len(TEST_QUESTIONS)
    accuracy = (correct / total) * 100

    output_file = OUTPUT_FOLDER / "rag_evaluation.json"

    with open(output_file, "w", encoding="utf-8") as file:
        json.dump(results, file, indent=4, ensure_ascii=False)

    print("\n" + "=" * 55)
    print("RAG EVALUATION COMPLETED")
    print("=" * 55)
    print("Total questions:", total)
    print("Correct answers:", correct)
    print("Failed answers:", total - correct)
    print("Evaluation accuracy:", round(accuracy, 2), "%")
    print("Saved to:", output_file)


if __name__ == "__main__":
    evaluate_rag()
