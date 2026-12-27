
import pymupdf as fitz
from pathlib import Path


def load_pdf(file_path):
    """Extract text from a PDF file."""

    document = fitz.open(file_path)

    pages = []

    for page_number, page in enumerate(document, start=1):
        text = page.get_text("text")

        if text.strip():
            pages.append({
                "page_number": page_number,
                "text": text
            })

    document.close()

    return pages


if __name__ == "__main__":
    pdf_path = Path("backend/data/sample_1.pdf")

    extracted_pages = load_pdf(pdf_path)

    print("Total pages:", len(extracted_pages))

    for page in extracted_pages:
        print(f"\nPage {page['page_number']}")
        print(page["text"][:500])
