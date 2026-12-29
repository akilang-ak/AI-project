
# Enterprise AI Customer Intelligence & Operations Platform

## 1. Project Overview

The Enterprise AI Customer Intelligence & Operations Platform is a five-day project that combines data engineering, machine learning, natural language processing, Retrieval-Augmented Generation (RAG), and AI agent technologies.

The platform demonstrates how enterprise customer data, sales information, support tickets, and company documents can be processed and used to support business operations.

## 2. Project Objectives

- Integrate and clean enterprise datasets.
- Perform customer data analysis and visualization.
- Predict customer churn.
- Analyze customer revenue.
- Perform customer segmentation.
- Classify customer support tickets.
- Extract entities from text.
- Build a hybrid document search system.
- Retrieve relevant information from company policies.
- Develop a multi-tool business operations agent.
- Implement human approval for CRM operations.
- Maintain audit logs and execution reports.

## 3. Technologies Used

| Area | Technologies |
|---|---|
| Programming | Python |
| Data Engineering | Pandas, NumPy |
| Machine Learning | Scikit-learn |
| NLP | TF-IDF, Regex, PyTorch |
| Document Processing | PyPDF, python-docx |
| Embeddings | Sentence Transformers |
| Semantic Search | Vector Search |
| Keyword Search | BM25 |
| Reranking | Cross-Encoder |
| Backend | FastAPI |
| API Testing | Swagger UI |
| Frontend | HTML, CSS, JavaScript |
| Data Storage | CSV, JSON, Pickle |

## 4. Project Structure

projectai/
|
|-- data/
|   |-- raw/
|   |-- processed/
|
|-- ml/
|   |-- models/
|
|-- nlp/
|   |-- models/
|   |-- reports/
|   |-- charts/
|
|-- rag/
|   |-- ingestion.py
|   |-- chunking.py
|   |-- embeddings.py
|   |-- hybrid_search.py
|   |-- reranker.py
|   |-- evaluation.py
|
|-- documents/
|   |-- raw/
|   |-- processed/
|
|-- app/
|   |-- database.py
|   |-- main.py
|   |-- routes.py
|
|-- agent/
|   |-- core.py
|   |-- planner.py
|   |-- memory.py
|   |-- audit.py
|   |-- report.py
|   |-- tests/
|
|-- tools/
|   |-- registry.py
|
|-- ui/
|   |-- index.html
|
|-- outputs/
|   |-- agent/
|   |-- charts/
|   |-- reports/
|   |-- evaluations/
|
|-- agent_api.py
|-- day5_agent.py
|-- day5_test.py
|-- README.md

## 5. Five-Day Development Summary

### Day 1 – Data Engineering

- Loaded customer, sales, and ticket datasets.
- Cleaned missing and inconsistent data.
- Performed exploratory data analysis.
- Joined customer and ticket records.
- Generated processed datasets and reports.

### Day 2 – Machine Learning

- Developed customer churn prediction models.
- Tested Logistic Regression, Decision Tree, and Random Forest.
- Performed revenue prediction.
- Implemented customer segmentation using K-Means.
- Evaluated clustering performance.

### Day 3 – Natural Language Processing

- Generated synthetic support ticket messages.
- Implemented text classification using TF-IDF.
- Developed a Logistic Regression classifier.
- Implemented regex-based entity extraction.
- Created a PyTorch classification demonstration.

### Day 4 – Hybrid RAG Knowledge Assistant

- Implemented document ingestion.
- Processed TXT, PDF, DOCX, and CSV documents.
- Created document chunks.
- Generated sentence embeddings.
- Implemented BM25 and vector search.
- Combined retrieval scores.
- Implemented Cross-Encoder reranking.
- Developed FastAPI endpoints for knowledge retrieval.

### Day 5 – Enterprise AI Agent

- Created a tool registry.
- Implemented a rule-based agent planner.
- Developed agent memory.
- Integrated sales and knowledge search tools.
- Implemented commission calculations.
- Added mock CRM updates.
- Implemented human approval and rejection.
- Added safety checks.
- Implemented audit logging.
- Generated execution reports.
- Built FastAPI agent endpoints.
- Created a frontend website.
- Added website approval buttons.
- Executed nine automated tests successfully.

## 6. How to Run the Project

Open PowerShell and navigate to the project directory:

    cd "C:\Users\hp\Downloads\Project file\projectai"

### Start the AI Agent Backend

    python -m uvicorn agent_api:app --reload

Backend URL:

    http://127.0.0.1:8000

API documentation:

    http://127.0.0.1:8000/docs

### Start the Frontend

Open another PowerShell terminal:

    cd "C:\Users\hp\Downloads\Project file\projectai"

    python -m http.server 5500 --directory ui

Frontend URL:

    http://127.0.0.1:5500

## 7. Available Agent Operations

| User Goal | Expected Result |
|---|---|
| Show me March sales | 482000 |
| Find the refund policy | Refund within 7 days |
| Find the delivery policy | 3 to 5 business days |
| Calculate 12% commission on March sales | 57840 |
| Update CRM customer record | Human approval required |

## 8. Human-in-the-Loop Approval

The agent supports approval and rejection of CRM operations.

Workflow:

1. User submits a CRM update request.
2. Agent creates a pending approval.
3. User reviews the requested change.
4. User selects Approve or Reject.
5. Approved actions execute.
6. Rejected actions do not execute.

Approval API:

    POST /agent/approval

Example request:

    {
        "action_id": "crm_001",
        "decision": "approve"
    }

## 9. Safety and Monitoring

The project includes:

- Input validation.
- Basic unsafe-instruction detection.
- Maximum goal length.
- Maximum agent execution steps.
- Human approval for CRM updates.
- Audit logging.
- Execution reports.
- Tool error handling.

## 10. Automated Testing

Run:

    python day5_test.py

Final test results:

- March sales: PASS
- Refund policy: PASS
- Delivery policy: PASS
- Commission calculation: PASS
- CRM approval: PASS
- CRM rejection: PASS
- Unsafe prompt blocking: PASS
- Empty goal validation: PASS
- Unknown tool handling: PASS

Total tests: 9

Passed: 9

Failed: 0

## 11. Project Limitations

This is an educational prototype.

- The agent planner uses predefined rules rather than an LLM.
- Sales records use sample data.
- CRM updates are simulated.
- The agent knowledge-search tool uses predefined responses rather than being connected directly to the Day 4 RAG API.
- Pending approvals are stored in memory.
- Safety checks are basic and do not provide complete prompt-injection protection.
- The project has not been validated for production deployment.

## 12. Future Improvements

- Integrate a real LLM-powered agent.
- Connect to a PostgreSQL database.
- Integrate the Day 4 RAG knowledge assistant.
- Add persistent approval storage.
- Add authentication and role-based access.
- Improve prompt-injection protection.
- Add real-time monitoring and usage tracking.
- Deploy the platform to a cloud environment.

## 13. Conclusion

This project demonstrates an end-to-end enterprise AI prototype combining data engineering, machine learning, NLP, hybrid document retrieval, and business operations automation.

It demonstrates how AI technologies can support customer intelligence, business decision-making, knowledge discovery, and controlled operational workflows.

---

Project: Enterprise AI Customer Intelligence & Operations Platform

Development Duration: 5 Days

Language: Python

## Project Features

- Customer churn prediction
- Revenue prediction
- Customer segmentation
- Support ticket classification
- Document intelligence
- RAG knowledge assistant
- Autonomous AI agent
- Human-in-the-Loop approval