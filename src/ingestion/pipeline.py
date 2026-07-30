from src.database.postgre import PostgreManager
from src.database.qdrant import QdrantManager
from src.embeddings.multimodal import MultimodalEmbeddings
from src.models.entities import Attraction


class IngestionPipeline:
    def __init__(self):
        self.embeddings = MultimodalEmbeddings()
        self.postgres = PostgreManager()
        self.qdrant = QdrantManager()

    def ingest_entity(
        self,
        entity: Attraction, # Use the base class
        text_descriptions: list[str],
        image_paths: list[str] = None,
    ):
        """Processes and stores a complete attraction entry across PostgreSQL and Qdrant."""
        
        # 1. Save structured data to PostgreSQL
        attraction_id = self.postgres.save(entity)
        
        if not attraction_id:
            print(f"Failed to save {entity.name} to PostgreSQL.")
            return

        # 2. Embed and upload Text Chunks in Batch
        if text_descriptions:
            # Pass the entire list of strings directly (no for-loop needed)
            text_vectors = self.embeddings.embed_texts(text_descriptions)
            
            text_payloads = [
                {
                    "attraction_id": attraction_id,
                    "name": entity.name,          
                    "category": entity.category,  
                    "text": desc,
                }
                for desc in text_descriptions
            ]

            self.qdrant.upsert_batch(
                collection_name="text_embeddings",
                vectors=text_vectors,
                payloads=text_payloads,
            )

        # 3. Embed and upload Images in Batch
        if image_paths:
            # Pass the entire list of image paths directly (no for-loop needed)
            image_vectors = self.embeddings.embed_images(image_paths)
            
            image_payloads = [
                {
                    "attraction_id": attraction_id,
                    "name": entity.name,
                    "category": entity.category,
                    "image_path": img_path,
                }
                for img_path in image_paths
            ]

            self.qdrant.upsert_batch(
                collection_name="image_embeddings",
                vectors=image_vectors,
                payloads=image_payloads,
            )

        print(f"Ingestion complete for '{entity.name}'!")