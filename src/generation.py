import re

from ollama import Client

from src.config import (
    LLM_MODEL,
    TEMPERATURE,
    OLLAMA_BASE_URL,
    COLLECTION_NAME
)

from src.prompts import (
    SYSTEM_PROMPT,
    build_prompt
)

from src.retrieval import retrieve_documents


# =====================================
# 1. Generate an answer using Ollama
# =====================================

def generate_answer(question, chunks):

    if not chunks:

        return (
            "I do not have enough information in the "
            "provided documents to answer this question."
        )

    prompt = build_prompt(
        question,
        chunks
    )

    client = Client(
        host=OLLAMA_BASE_URL
    )

    response = client.chat(
        model=LLM_MODEL,

        messages=[
            {
                "role": "system",
                "content": SYSTEM_PROMPT
            },
            {
                "role": "user",
                "content": prompt
            }
        ],

        options={
            "temperature": TEMPERATURE
        },

        stream=False
    )

    return response.message.content


# =====================================
# 2. Extract valid cited sources
# =====================================

def extract_sources(answer, chunks):

    citation_numbers = re.findall(
        r"\[S(\d+)\]",
        answer
    )

    sources = []

    seen = set()

    for number in citation_numbers:

        index = int(number) - 1

        if 0 <= index < len(chunks):

            if index in seen:
                continue

            seen.add(index)

            chunk = chunks[index]

            sources.append({
                "citation": f"S{index + 1}",

                "source": chunk["metadata"]["source"],

                "page": chunk["metadata"]["page"],

                "text": chunk["text"],

                "similarity": chunk["similarity"],

                "rerank_score": chunk.get("rerank_score")
            })

    return sources


# =====================================
# 3. Complete question-answering pipeline
# =====================================

def ask_question(
    question,
    collection_name=COLLECTION_NAME,
    embedding_model=None,
    reranker_model=None,
    use_reranking=True
):

    chunks = retrieve_documents(
        question,
        collection_name=collection_name,
        embedding_model=embedding_model,
        reranker_model=reranker_model,
        use_reranking=use_reranking
    )

    answer = generate_answer(
        question,
        chunks
    )

    sources = extract_sources(
        answer,
        chunks
    )

    return {
        "question": question,
        "answer": answer,
        "sources": sources,
        "retrieved_chunks": chunks
    }


# =====================================
# Independent test
# =====================================

if __name__ == "__main__":

    question = input("\nAsk a question: ")

    result = ask_question(question)

    print("\nANSWER:\n")

    print(result["answer"])

    print("\nSOURCES:\n")

    for source in result["sources"]:

        print(
            f"[{source['citation']}] "
            f"{source['source']} "
            f"- Page {source['page']}"
        )

        print(source["text"])

        print("-" * 50)