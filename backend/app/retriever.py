
import re

from .embedding_model import generate_embeddings
from . import vector_store


def normalize_text(text):
    """Normalize text for duplicate comparison."""

    text = text.lower()

    # Remove punctuation while preserving numbers and currency symbols.
    text = re.sub(r"[^\w\s₹%]", " ", text)

    # Remove extra spaces and line breaks.
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def normalize_faq(text):
    """
    Extract the FAQ question and answer.

    Ignore:
    - FAQ IDs
    - Variable query/case/inquiry labels
    - Reference codes
    - Additional metadata
    """

    # Remove FAQ ID from the beginning.
    text = re.sub(
        r"^Q\d{3}:\s*",
        "",
        text,
        count=1,
        flags=re.IGNORECASE
    )

    # Remove variable labels.
    text = re.sub(
        r"\s*\([^)]*(?:query|case|inquiry)\s*\d+\)",
        "",
        text,
        flags=re.IGNORECASE | re.DOTALL
    )

    # Separate question and answer.
    parts = text.split("\n", 1)

    question = parts[0] if parts else ""
    answer = parts[1] if len(parts) > 1 else ""

    # Remove reference section.
    answer = re.split(
        r"\[\s*Reference\b",
        answer,
        maxsplit=1,
        flags=re.IGNORECASE
    )[0]

    # Remove metadata bullets.
    answer = re.split(
        r"\n\s*[•●]",
        answer,
        maxsplit=1
    )[0]

    question_key = normalize_text(question)
    answer_key = normalize_text(answer)

    return question_key + " " + answer_key


def retrieve_documents(question, top_k=5, candidate_k=50):
    """
    Retrieve relevant documents from ChromaDB.

    Remove duplicate FAQ entries while preserving
    original document text and metadata.
    """

    # Step 1: Generate embedding for the question.
    question_embedding = generate_embeddings([question])

    # Step 2: Query the CURRENT ChromaDB collection.
    # Access through vector_store to avoid using a stale reference.
    results = vector_store.collection.query(
        query_embeddings=question_embedding.tolist(),
        n_results=candidate_k
    )

    retrieved_documents = []
    seen_faqs = set()

    documents = results["documents"][0]
    metadatas = results["metadatas"][0]
    distances = results["distances"][0]

    # Step 3: Remove duplicate FAQs.
    for index, document in enumerate(documents):

        metadata = metadatas[index]

        if metadata.get("chunk_type") == "faq":

            comparison_key = normalize_faq(document)

            if comparison_key in seen_faqs:
                continue

            seen_faqs.add(comparison_key)

        retrieved_documents.append({
            "text": document,
            "metadata": metadata,
            "distance": distances[index]
        })

        if len(retrieved_documents) >= top_k:
            break

    return retrieved_documents


if __name__ == "__main__":

    test_questions = [
        "What penalty is charged if I break my Fixed Deposit before maturity?",
        "What happens when a UPI payment fails?",
        "How is the Minimum Amount Due calculated on my credit card?",
        "What is the minimum balance required for a savings account?",
        "What is the minimum age to apply for a personal loan?",
        "What documents are required for Video KYC?",
        "Does FinBase provide home insurance?"
    ]

    for question in test_questions:

        print("\n" + "=" * 80)
        print("QUESTION:", question)
        print("=" * 80)

        results = retrieve_documents(question)

        if not results:
            print("No relevant documents found.")
            continue

        for index, result in enumerate(results, start=1):

            print(f"\nResult {index}")

            print(
                "Source:",
                result["metadata"].get("source")
            )

            print(
                "Page:",
                result["metadata"].get("page_number")
            )

            print(
                "Type:",
                result["metadata"].get("chunk_type")
            )

            print(
                "FAQ ID:",
                result["metadata"].get("faq_id")
            )

            print(
                "Distance:",
                round(result["distance"], 4)
            )

            print("Text:", result["text"][:500])
