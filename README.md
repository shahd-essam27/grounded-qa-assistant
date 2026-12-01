# Grounded Q&A Assistant | Week 6

**Retrieval-Augmented Generation (RAG) · AI Engineering · Intermediate to Advanced**

## Overview

This project explores how Large Language Models (LLMs) can answer questions using external documents rather than relying solely on their training knowledge. Week 6 focuses on building, optimizing and evaluating an end-to-end Retrieval-Augmented Generation (RAG) system.

The final goal is a portfolio-grade assistant that retrieves relevant information from a real document collection, generates grounded answers and provides citations so users can verify the supporting evidence.

## Learning outcomes

| Outcome | Description |
|---|---|
| LO 6.1 | Build a complete RAG pipeline covering document loading, chunking, embedding, retrieval and grounded generation. |
| LO 6.2 | Use LangChain or LlamaIndex to answer questions over PDFs and web pages with source citations. |
| LO 6.3 | Optimize retrieval using chunk size, overlap, top-k and re-ranking to help reduce hallucinations. |
| LO 6.4 | Evaluate faithfulness, answer relevance and retrieval precision. |
| LO 6.5 | Understand when to choose RAG instead of fine-tuning or long-context prompting. |

## Project architecture

The system consists of two connected pipelines.

### Ingestion pipeline

```text
PDFs / Web pages
       |
Document loading
       |
Chunking + source metadata
       |
Embedding model
       |
Vector index
```

Documents are loaded and divided into smaller passages. Each passage is converted into a numerical embedding and indexed for retrieval. Source metadata, such as a PDF page number or web URL, is retained for citations.

### Query pipeline

```text
User question
       |
Retrieve relevant passages from index
       |
Re-rank retrieved passages
       |
Augment prompt with selected context
       |
LLM generates grounded answer
       |
Answer + source citations
```

When a user asks a question, the system retrieves relevant passages, improves their ordering through re-ranking and passes the selected evidence to an LLM. The assistant is designed to acknowledge insufficient evidence rather than invent an answer. Citations make the supporting passages traceable.

## Practical labs

| Lab | Focus | Expected output |
|---|---|---|
| 6.1 — Chat with your PDF | End-to-end PDF retrieval and generation | Answers with page citations |
| 6.2 — RAG frameworks | Implement the same corpus with LangChain and LlamaIndex | Framework comparison |
| 6.3 — Retrieval optimization | Add a re-ranker and compare retrieval performance | Results on 10 test questions |
| 6.4 — RAG evaluation | Evaluate faithfulness and relevance | Evaluation scores and report |

## Final mini-project — Grounded Q&A Assistant

The final application will combine the techniques learned in the practical labs into a polished document-based question-answering assistant. It will use a real, sizeable corpus, such as university materials, a handbook or a collection of research papers.

### Planned features

- Repeatable document ingestion and indexing.
- Semantic retrieval with configurable retrieval settings.
- Improved retrieval through re-ranking, with hybrid search and query rewriting explored during experimentation.
- Evidence-based answers with source and page citations where available.
- Handling of questions for which the corpus provides insufficient evidence.
- A clean user interface for asking questions and viewing answers.
- An evaluation report documenting system quality and limitations.

## Technology stack

| Component | Planned technology |
|---|---|
| Programming language | Python |
| Development environment | VS Code, one root virtual environment |
| RAG orchestration | LangChain and LlamaIndex |
| Document sources | PDFs and web pages |
| Embedding model and vector store | To be selected |
| Language model | To be selected; free or local options preferred |
| Evaluation | Ragas or documented equivalent |
| User interface and deployment | To be selected |
| Version control | Git and GitHub |

## Evaluation strategy

The project will evaluate both retrieval and answer generation. Retrieval precision and recall measure how well relevant evidence is selected. Faithfulness measures whether generated claims are supported by retrieved context, while answer relevance measures how well the response addresses the question.

A set of 10 test questions will be used to compare retrieval before and after re-ranking. The final assistant will also be evaluated, with results, failure cases and design trade-offs documented in an evaluation report. No performance scores are claimed before testing.

## Suggested repository structure

```text
week6-grounded-qa/
├── .gitignore
├── .env.example
├── requirements.txt
├── README.md
├── PROGRESS.md
├── notes/
├── data/
├── labs/
│   ├── lab_6_1_pdf_rag/
│   ├── lab_6_2_frameworks/
│   ├── lab_6_3_reranking/
│   └── lab_6_4_evaluation/
├── src/
│   ├── ingestion.py
│   ├── retrieval.py
│   └── generation.py
├── evaluation/
├── tests/
└── app.py
```

| Path | Purpose |
|---|---|
| `notes/` | Theoretical foundations and conceptual explanations. |
| `data/` | Permitted source documents for ingestion. |
| `labs/` | Independent implementations of the four practical labs. |
| `src/ingestion.py` | Load, chunk, embed and index documents. |
| `src/retrieval.py` | Retrieve and re-rank relevant passages. |
| `src/generation.py` | Generate grounded answers with citations. |
| `evaluation/` | Evaluation datasets, scripts, results and reports. |
| `tests/` | Functional and integration tests. |
| `app.py` | Entry point for the final application's user interface. |
| `requirements.txt` | Shared Python dependencies. |
| `.env.example` | Example environment configuration without secrets. |
| `PROGRESS.md` | Detailed milestones, tasks and completion tracking. |

The structure is proposed and will be updated to reflect the actual implementation. Virtual environments, credentials and private documents will not be committed to Git.

## Expected deliverables

The completed project will include a deployed application, a reusable ingestion script, an evaluation table and a README explaining the final architecture and design choices. The four practical labs will provide additional evidence of the learning process.

## Project status

This repository is currently in the planning stage. Implementation details, installation and usage commands, evaluation results and the deployment URL will be documented as they become available. Detailed milestone and task tracking is maintained separately in [PROGRESS.md](PROGRESS.md).

## Learning resources

- [LangChain documentation](https://docs.langchain.com/)
- [LlamaIndex documentation](https://docs.llamaindex.ai/)
- [Ragas documentation](https://docs.ragas.io/)

**Roadmap reference:** Helwan Career Center — 12-Week Industry Roadmap, Week 6: RAG Pipelines, pages 16–17.
