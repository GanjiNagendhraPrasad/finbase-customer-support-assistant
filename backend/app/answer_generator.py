
import os
import ollama

from dotenv import load_dotenv
from groq import Groq

from .retriever import retrieve_documents


# Load environment variables from project-root .env
load_dotenv()

# LLM provider: local or groq
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "local").lower()

# Model configurations
OLLAMA_MODEL = "gemma:2b"
GROQ_MODEL = "openai/gpt-oss-120b"

# Initial relevance threshold
MAX_DISTANCE = 0.75


def build_context(documents):
    """Build context with source filename and page number."""

    context_parts = []

    for index, document in enumerate(documents, start=1):

        metadata = document["metadata"]

        source = metadata.get("source", "Unknown")
        page = metadata.get("page_number", "Unknown")

        context_parts.append(
            f"""
Document {index}
Source: {source}
Page: {page}

Content:
{document["text"]}
"""
        )

    return "\n\n".join(context_parts)


def generate_with_ollama(prompt):
    """Generate an answer using local Ollama."""

    response = ollama.chat(
        model=OLLAMA_MODEL,
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ],
        options={
            "temperature": 0.1
        }
    )

    return response["message"]["content"].strip()


def generate_with_groq(prompt):
    """Generate an answer using Groq cloud API."""

    api_key = os.getenv("GROQ_API_KEY")

    if not api_key:
        raise ValueError(
            "GROQ_API_KEY is missing from the .env file."
        )

    client = Groq(api_key=api_key)

    response = client.chat.completions.create(
        model=GROQ_MODEL,
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ],
        temperature=0.1
    )

    return response.choices[0].message.content.strip()


def generate_answer(question):
    """Retrieve documents and generate a grounded answer."""

    # Step 1: Retrieve documents.
    documents = retrieve_documents(
        question,
        top_k=5,
        candidate_k=50
    )

    # Step 2: Filter documents using relevance threshold.
    relevant_documents = [
        document
        for document in documents
        if document["distance"] <= MAX_DISTANCE
    ]

    # Step 3: Abstain if no relevant documents exist.
    if not relevant_documents:
        return {
            "answer": (
                "I couldn't find sufficient information "
                "about this question in the available "
                "FinBase documents. Please contact "
                "FinBase customer support for confirmation."
            ),
            "sources": []
        }

    # Step 4: Build context.
    context = build_context(relevant_documents)

    # Step 5: Build prompt.
    prompt = f"""
You are FinBase's customer support assistant.

Answer the customer's question using ONLY the
information provided in the CONTEXT.

STRICT RULES:
1. Do not use outside knowledge.
2. Do not invent policies, amounts, dates or procedures.
3. If the context does not contain the answer,
   clearly say that the information is unavailable.
4. Give a simple and direct answer.
5. Include source citations using the exact PDF
   filename and page number provided in the context.
6. Do not create or modify source references.
7. When the context states that an account is a
   zero-balance account, explain that no minimum
   balance is required.
8. Use clear, natural customer-friendly language.
9. Do not begin answers with "According to Document 1".

CONTEXT:
{context}

CUSTOMER QUESTION:
{question}

ANSWER:
"""

    try:

        # Step 6: Select LLM provider.
        if LLM_PROVIDER == "groq":

            answer = generate_with_groq(prompt)

        elif LLM_PROVIDER == "local":

            answer = generate_with_ollama(prompt)

        else:

            raise ValueError(
                f"Unsupported LLM provider: {LLM_PROVIDER}"
            )

        # Step 7: Apply deterministic zero-balance wording.
        question_lower = question.lower()

        is_savings_balance_question = (
            "minimum balance" in question_lower
            and "savings" in question_lower
        )

        zero_balance_found = any(
            "zero balance" in document["text"].lower()
            or "zero-balance" in document["text"].lower()
            for document in relevant_documents
        )

        if is_savings_balance_question and zero_balance_found:

            answer = (
                "FinBase Digital Savings Account is a "
                "zero-balance account. No minimum balance "
                "is required, and no penalty is charged "
                "for maintaining a zero balance."
            )

        # Step 8: Collect source information.
        sources = []

        for document in relevant_documents:

            metadata = document["metadata"]

            source_info = {
                "source": metadata.get("source"),
                "page": metadata.get("page_number")
            }

            if source_info not in sources:
                sources.append(source_info)

        return {
            "answer": answer,
            "sources": sources
        }

    except Exception as error:

        # Print actual error in terminal for debugging.
        print("\nLLM ERROR:", repr(error))

        return {
            "answer": (
                "Unable to generate an answer right now. "
                "Please check the configured LLM provider "
                "and its availability."
            ),
            "sources": [],
            "error": str(error)
        }


if __name__ == "__main__":

    print("FinBase Customer Support Assistant")
    print("LLM Provider:", LLM_PROVIDER)

    while True:

        question = input(
            "\nEnter your question (type exit to stop): "
        )

        if question.lower().strip() == "exit":
            print("Assistant stopped.")
            break

        result = generate_answer(question)

        print("\nAssistant:")
        print(result["answer"])

        print("\nSources:")

        if result["sources"]:

            for source in result["sources"]:
                print(
                    f"- {source['source']}, "
                    f"Page {source['page']}"
                )

        else:
            print("No sources available.")
