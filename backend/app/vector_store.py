
import chromadb
from pathlib import Path


# 1. Define the project database location
BASE_DIR = Path(__file__).resolve().parents[2]
DB_PATH = BASE_DIR / "backend" / "chroma_db"


# 2. Create a persistent ChromaDB client
client = chromadb.PersistentClient(
    path=str(DB_PATH)
)


# 3. Create or access the FinBase collection
COLLECTION_NAME = "finbase_knowledge"

collection = client.get_or_create_collection(
    name=COLLECTION_NAME
)


# 4. Store document chunks and their embeddings
def store_chunks(chunks):

    if not chunks:
        print("No chunks available to store.")
        return

    ids = [chunk["id"] for chunk in chunks]

    documents = [chunk["text"] for chunk in chunks]

    embeddings = [
        chunk["embedding"] for chunk in chunks
    ]

    metadatas = [
        chunk["metadata"] for chunk in chunks
    ]

    collection.upsert(
        ids=ids,
        documents=documents,
        embeddings=embeddings,
        metadatas=metadatas
    )

    print("Chunks stored:", len(chunks))


# 5. Reset the collection before fresh ingestion
def reset_collection():

    global collection

    client.delete_collection(
        name=COLLECTION_NAME
    )

    collection = client.get_or_create_collection(
        name=COLLECTION_NAME
    )

    print("Old collection deleted.")
    print("New collection created.")


# 6. Display collection information
if __name__ == "__main__":

    print("Collection name:", collection.name)

    print("Database location:", DB_PATH)

    print("Current stored records:", collection.count())
