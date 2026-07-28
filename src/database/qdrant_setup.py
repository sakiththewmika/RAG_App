import os
from dotenv import load_dotenv
from qdrant_client import QdrantClient
from qdrant_client.http import models

load_dotenv()

def init_qdrant_collections(
    host="localhost", 
    port=6333, 
    col_384_name="text_embeddings_384",
    col_512_name="image_embeddings_512"
):
    """
    Connects to Qdrant and ensures collections for 384d and 512d vectors 
    exist with strict dimension and distance metrics.
    Safe to call repeatedly (idempotent).
    """
    print(f"Connecting to QdrantClient at {host}:{port}...")
    client = QdrantClient(host=host, port=port)
    
    # 1. Initialize 384-length collection (e.g., for text embeddings)
    if not client.collection_exists(collection_name=col_384_name):
        client.create_collection(
            collection_name=col_384_name,
            vectors_config=models.VectorParams(
                size=384,
                distance=models.Distance.COSINE
            )
        )
        print(f"✅ Collection '{col_384_name}' created (Dim: 384, Metric: Cosine).")
    else:
        print(f"ℹ️ Collection '{col_384_name}' already exists.")

    # 2. Initialize 512-length collection (e.g., for image embeddings)
    if not client.collection_exists(collection_name=col_512_name):
        client.create_collection(
            collection_name=col_512_name,
            vectors_config=models.VectorParams(
                size=512,
                distance=models.Distance.COSINE
            )
        )
        print(f"✅ Collection '{col_512_name}' created (Dim: 512, Metric: Cosine).")
    else:
        print(f"ℹ️ Collection '{col_512_name}' already exists.")

    return client

if __name__ == "__main__":
    # Fetch connection config from environment variables
    QDRANT_HOST = os.getenv("QDRANT_HOST", "localhost")
    QDRANT_PORT = int(os.getenv("QDRANT_PORT", 6333))
    
    # Collection names
    COL_384 = "text_embeddings_384"
    COL_512 = "image_embeddings_512"
    
    # Initialize Collections & Workspace
    client = init_qdrant_collections(
        host=QDRANT_HOST,
        port=QDRANT_PORT,
        col_384_name=COL_384,
        col_512_name=COL_512
    )
    
    # List active collections
    collections = client.get_collections().collections
    collection_names = [col.name for col in collections]
    
    print("\n--- Qdrant Initialization Complete ---")
    print(f"Active Workspace Collections: {collection_names}")