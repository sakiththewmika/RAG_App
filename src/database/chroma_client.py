import os
import chromadb
from chromadb.config import Settings
from dotenv import load_dotenv

load_dotenv()

def setup_tenant_and_db(
    host="localhost", 
    port=8000, 
    tenant_name="tourism_tenant", 
    database_name="tourism_database"
):
    """
    Uses the AdminClient to initialize system-level structures (Tenants and Databases).
    Safe to call repeatedly (idempotent).
    """
    print(f"Connecting to ChromaDB AdminClient at {host}:{port}...")
    admin_client = chromadb.AdminClient(
        settings=Settings(
            chroma_api_impl="chromadb.api.fastapi.FastAPI",
            chroma_server_host=host,
            chroma_server_http_port=port
        )
    )
    
    # Create or ensure Tenant exists
    try:
        admin_client.create_tenant(name=tenant_name)
        print(f"Tenant '{tenant_name}' created successfully.")
    except Exception:
        print(f"Tenant '{tenant_name}' already exists.")
        
    # Create or ensure Database exists under that Tenant
    try:
        admin_client.create_database(name=database_name, tenant=tenant_name)
        print(f"Database '{database_name}' created under tenant '{tenant_name}'.")
    except Exception:
        print(f"Database '{database_name}' already exists under tenant '{tenant_name}'.")

def init_collections(
    host="localhost", 
    port=8000, 
    tenant_name="tourism_tenant", 
    database_name="tourism_database",
    col_384_name="embeddings_384d",
    col_512_name="embeddings_512d"
):
    """
    Uses HttpClient scoped to a specific tenant/database to create or fetch 
    collections optimized for 384 and 512 vector lengths.
    """
    print(f"\nConnecting HttpClient to workspace [{tenant_name}/{database_name}]...")
    client = chromadb.HttpClient(
        host=host, 
        port=port, 
        tenant=tenant_name, 
        database=database_name
    )
    
    # Initialize 384-length collection
    col_384 = client.get_or_create_collection(
        name=col_384_name,
        metadata={
            "hnsw:space": "cosine",       # Standard similarity metric for embeddings
            "expected_dimension": 384     # Schema documentation tag
        }
    )
    print(f"Collection '{col_384.name}' ready (Expected Dim: 384).")
    
    # Initialize 512-length collection
    col_512 = client.get_or_create_collection(
        name=col_512_name,
        metadata={
            "hnsw:space": "cosine", 
            "expected_dimension": 512
        }
    )
    print(f"Collection '{col_512.name}' ready (Expected Dim: 512).")
    
    return client, col_384, col_512

if __name__ == "__main__":
    # Fetch connection config from environment variables
    CHROMA_HOST = os.getenv("CHROMA_HOST", "localhost")
    CHROMA_PORT = int(os.getenv("CHROMA_PORT", 8000))
    
    TENANT = "tourism_tenant"
    DATABASE = "tourism_database"
    
    # Step 1: Admin Infrastructure Setup
    setup_tenant_and_db(
        host=CHROMA_HOST,
        port=CHROMA_PORT,
        tenant_name=TENANT,
        database_name=DATABASE
    )
    
    # Step 2: Collection Initialization & Workspace Binding
    client, col_384, col_512 = init_collections(
        host=CHROMA_HOST,
        port=CHROMA_PORT,
        tenant_name=TENANT,
        database_name=DATABASE,
        col_384_name="text_embeddings_384",
        col_512_name="image_embeddings_512"
    )
    
    print("\n--- ChromaDB Initialization Complete ---")
    print(f"Active Workspace Collections: {[c.name for c in client.list_collections()]}")