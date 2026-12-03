
from pathlib import Path
from sentence_transformers import SentenceTransformer
import chromadb


ROOT = Path(__file__).resolve().parent.parent

CHROMA_PATH = ROOT / "outputs" / "chroma_db"
COLLECTION_NAME = "tata_play_policies"
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"


def chunk_text(text, size=400, overlap=60):
    """Split text into overlapping chunks."""
    chunks = []
    step = size - overlap
    start = 0

    while start + overlap < len(text):
        chunks.append(text[start:start + size])
        start += step

    return chunks


def retrieve_policy(query, top_k=3):
    """Retrieve policy chunks from the existing ChromaDB collection."""

    client = chromadb.PersistentClient(path=str(CHROMA_PATH))

    collection = client.get_collection(
        name=COLLECTION_NAME
    )

    embedding_model = SentenceTransformer(
        EMBEDDING_MODEL_NAME
    )

    query_embedding = embedding_model.encode(
        [query]
    ).tolist()

    results = collection.query(
        query_embeddings=query_embedding,
        n_results=top_k
    )

    retrieved_documents = []

    for document, metadata, distance in zip(
        results["documents"][0],
        results["metadatas"][0],
        results["distances"][0]
    ):
        retrieved_documents.append({
            "document": document,
            "source": metadata["source"],
            "distance": distance
        })

    return retrieved_documents
