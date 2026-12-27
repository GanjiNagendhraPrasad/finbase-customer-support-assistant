
import re
from pathlib import Path


def split_text(text, chunk_size=500, overlap=100):
    """Split normal document text into overlapping chunks."""

    if chunk_size <= 0:
        raise ValueError("chunk_size must be greater than zero")

    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap must be between 0 and chunk_size")

    chunks = []
    start = 0

    while start < len(text):
        end = start + chunk_size
        chunk_text = text[start:end].strip()

        if chunk_text:
            chunks.append(chunk_text)

        start += chunk_size - overlap

    return chunks


def normalize_faq(text):
    """
    Normalize FAQ text for duplicate detection.

    Preserve the complete question, answer, reference codes,
    and metadata. Remove only FAQ IDs and varying query labels.
    """

    text = text.strip().lower()

    # Remove FAQ ID from the beginning.
    text = re.sub(
        r"^q\d{3}:\s*",
        "",
        text,
        count=1
    )

    # Remove varying descriptions such as:
    # (Wealth product query 62)
    text = re.sub(
        r"\s*\([^)]*query\s+\d+\)",
        "",
        text,
        flags=re.IGNORECASE
    )

    # Normalize whitespace.
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def create_chunks(pages, chunk_size=500, overlap=100):
    """Create content chunks and remove exact duplicate FAQs."""

    chunks = []
    seen_faqs = set()

    for page in pages:

        text = page["text"]

        # Identify FAQ entries.
        faq_matches = list(
            re.finditer(r"(?m)^Q\d{3}:", text)
        )

        if faq_matches:

            # Process content before the first FAQ.
            normal_text = text[:faq_matches[0].start()]

            for part in split_text(
                normal_text,
                chunk_size,
                overlap
            ):
                chunks.append({
                    "text": part,
                    "page_number": page["page_number"],
                    "chunk_type": "content"
                })

            # Process each FAQ separately.
            for index, match in enumerate(faq_matches):

                start = match.start()

                if index + 1 < len(faq_matches):
                    end = faq_matches[index + 1].start()
                else:
                    end = len(text)

                faq_text = text[start:end].strip()

                if not faq_text:
                    continue

                # Normalize complete FAQ for duplicate detection.
                normalized_text = normalize_faq(faq_text)

                if not normalized_text:
                    continue

                # Skip only exact normalized duplicates.
                if normalized_text in seen_faqs:
                    continue

                seen_faqs.add(normalized_text)

                chunks.append({
                    "text": faq_text,
                    "page_number": page["page_number"],
                    "chunk_type": "faq",
                    "faq_id": match.group()[:-1]
                })

        else:

            # Process pages without FAQ entries.
            for part in split_text(
                text,
                chunk_size,
                overlap
            ):
                chunks.append({
                    "text": part,
                    "page_number": page["page_number"],
                    "chunk_type": "content"
                })

    return chunks


if __name__ == "__main__":

    from .document_loader import load_pdf

    pdf_path = Path("backend/data/sample_1.pdf")

    pages = load_pdf(pdf_path)

    result = create_chunks(pages)

    faq_chunks = [
        chunk for chunk in result
        if chunk["chunk_type"] == "faq"
    ]

    content_chunks = [
        chunk for chunk in result
        if chunk["chunk_type"] == "content"
    ]

    print("Total pages:", len(pages))
    print("Total chunks:", len(result))
    print("FAQ chunks:", len(faq_chunks))
    print("Content chunks:", len(content_chunks))

    print("\nRemaining FAQ IDs:")

    for chunk in faq_chunks:
        print(
            chunk["faq_id"],
            chunk["text"].splitlines()[0]
        )

    print("\nFirst 3 FAQ chunks:")

    for chunk in faq_chunks[:3]:

        print("\nFAQ ID:", chunk["faq_id"])
        print("Page:", chunk["page_number"])
        print("Text:", chunk["text"][:700])
