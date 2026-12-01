import re


INSUFFICIENT_EVIDENCE = (
    "I do not have enough information in the "
    "provided documents to answer this question."
)


# =====================================
# 1. Extract citation numbers
# =====================================

def get_citation_numbers(answer):

    numbers = re.findall(
        r"\[S(\d+)\]",
        answer
    )

    return [int(number) for number in numbers]


# =====================================
# 2. Check insufficient-evidence response
# =====================================

def is_insufficient_evidence(answer):

    normalized = " ".join(
        answer.lower().split()
    )

    expected = INSUFFICIENT_EVIDENCE.lower()

    return normalized == expected


# =====================================
# 3. Validate answer structure
# =====================================

def validate_answer(answer, chunks):

    if not answer or not answer.strip():

        return False, "Empty answer."

    if is_insufficient_evidence(answer):

        return True, "Insufficient evidence response."

    if not chunks:

        return False, "No supporting passages."

    citation_numbers = get_citation_numbers(answer)

    if not citation_numbers:

        return False, "Answer contains no citations."

    invalid_numbers = [
        number
        for number in citation_numbers
        if number < 1 or number > len(chunks)
    ]

    if invalid_numbers:

        return False, "Answer contains invalid citations."

    return True, "Citation structure is valid."


# =====================================
# Independent test
# =====================================

if __name__ == "__main__":

    chunks = [
        {"text": "RAG uses document retrieval."},
        {"text": "RAG supports grounded generation."}
    ]

    answers = [
        "RAG uses retrieval [S1].",

        "RAG uses retrieval.",

        "RAG uses retrieval [S9].",

        INSUFFICIENT_EVIDENCE,

        ""
    ]

    for answer in answers:

        valid, reason = validate_answer(
            answer,
            chunks
        )

        print("Answer:", answer)

        print("Valid:", valid)

        print("Reason:", reason)

        print("-" * 40)