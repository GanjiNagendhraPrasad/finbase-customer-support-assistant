
from pathlib import Path

from .document_loader import load_pdf
from .text_chunker import create_chunks
from .embedding_model import generate_embeddings
from .vector_store import store_chunks, reset_collection


BASE_DIR = Path(__file__).resolve().parents[2]
DATA_DIR = BASE_DIR / "backend" / "data"


def ingest_documents():

    all_chunks = []

    pdf_files = sorted(DATA_DIR.glob("*.pdf"))

    print("PDF files found:", len(pdf_files))

    for pdf_path in pdf_files:

        print(f"\nProcessing: {pdf_path.name}")

        # 1. Extract text from PDF
        pages = load_pdf(pdf_path)

        # 2. Create FAQ-aware and normal content chunks
        chunks = create_chunks(pages)

        # 3. Generate embeddings for all chunks
        texts = [chunk["text"] for chunk in chunks]

        embeddings = generate_embeddings(texts)

        # 4. Attach IDs, embeddings and metadata
        for index, chunk in enumerate(chunks):

            all_chunks.append({
                "id": (
                    f"{pdf_path.stem}_"
                    f"page_{chunk['page_number']}_"
                    f"chunk_{index}"
                ),

                "text": chunk["text"],

                "embedding": embeddings[index].tolist(),

                "metadata": {
                    "source": pdf_path.name,
                    "page_number": chunk["page_number"],
                    "chunk_type": chunk["chunk_type"],
                    "faq_id": chunk.get("faq_id", "")
                }
            })

        print("Chunks created:", len(chunks))

    # 5. Store all chunks in ChromaDB
    store_chunks(all_chunks)

    print("\nIngestion completed successfully!")
    print("Total chunks indexed:", len(all_chunks))


if __name__ == "__main__":

    # 6. Remove old collection and create a fresh one
    reset_collection()

    # 7. Ingest all six PDFs
    ingest_documents()
