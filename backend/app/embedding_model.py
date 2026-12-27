
from sentence_transformers import SentenceTransformer

# Load the pre-trained embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")


def generate_embeddings(texts):
    """
    Convert a list of text chunks into numerical vectors.
    """
    embeddings = model.encode(texts)

    return embeddings


if __name__ == "__main__":
    sample_texts = [
        "How can I open a fixed deposit?",
        "What is the process for creating an FD?",
        "How can I make a UPI payment?"
    ]

    vectors = generate_embeddings(sample_texts)

    print("Number of sentences:", len(sample_texts))
    print("Embedding shape:", vectors.shape)

    print("\nFirst embedding:")
    print(vectors[0])
