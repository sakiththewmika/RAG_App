from src.database.postgre import PostgreManager
from src.database.qdrant import QdrantManager

def initialize_infrastructure():
    print("Starting database initialization...")
    
    # 1. Setup PostgreSQL Tables
    pg_manager = PostgreManager()
    pg_manager.create_tables()
    
    # 2. Setup Qdrant Collections
    qdrant_manager = QdrantManager()
    qdrant_manager.init_collections()
    
    print("Database initialization complete!")

if __name__ == "__main__":
    initialize_infrastructure()