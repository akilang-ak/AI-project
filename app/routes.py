
from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from rag.reranker import rerank_results
from rag.hybrid_search import hybrid_search

router = APIRouter()


class QuestionRequest(BaseModel):
    question: str = Field(min_length=3,max_length=1000)


@router.get("/health")
def health_check():
    return {
        "status": "healthy",
        "service": "Enterprise RAG Assistant"
    }


@router.post("/ask")
def ask_question(request: QuestionRequest):

    question = request.question.strip()

    if not question:
        raise HTTPException(status_code=400,detail="Question cannot be empty")

    try:
        search_results = hybrid_search(question, top_k=5)

        final_results = rerank_results(question,search_results,top_k=3)

        if not final_results:
            return {
                "question": question,
                "answer": "I could not find relevant information.",
                "sources": []
            }

        context = " ".join(item["chunk"]["text"]for item in final_results)

        sentences = [
            sentence.strip()
            for sentence in context.replace("\n", " ").split(".")
            if sentence.strip()
        ]

        question_words = set(question.lower().split())

        stop_words = {
            "how", "can", "the", "a", "an", "is",
            "are", "what", "when", "where", "do",
            "does", "customers", "customer", "to",
            "for", "of", "their", "they"
        }

        question_words -= stop_words

        scored_sentences = []

        for sentence in sentences:
            sentence_words = set(sentence.lower().split())
            score = len(question_words.intersection(sentence_words))

            if score >= 1:
                scored_sentences.append((score, sentence))

        scored_sentences.sort(key=lambda item: item[0],reverse=True)

        answer = ". ".join(sentence for score, sentence in scored_sentences[:2])

        if "refund" in question.lower():
            requirement = (
                "Refund requests must include the order ID "
                "and purchase details"
            )

            if requirement.lower() in context.lower():
                if requirement.lower() not in answer.lower():
                    answer += ". " + requirement

        if not answer:
            answer = (
                "Relevant information was found, "
                "but a direct answer could not be extracted."
            )

        sources = list(dict.fromkeys(item["chunk"]["source"]for item in final_results))

        return {
            "question": question,
            "answer": answer,
            "sources": sources,
            "retrieved_chunks": len(final_results)
        }

    except Exception as error:
        raise HTTPException(status_code=500,detail=f"Question processing failed: {str(error)}")
