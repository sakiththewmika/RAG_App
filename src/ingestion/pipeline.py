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
        entity: Attraction, 
        text_descriptions: list[str],
        image_paths: list[str] = None,
        image_captions: list[str] = None,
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
                    "district": entity.district,
                    "province": entity.province,
                    "text": desc,
                }
                for desc in text_descriptions
            ]

            self.qdrant.upsert_batch(
                collection_name="text_embeddings",
                vectors=text_vectors,
                payloads=text_payloads,
            )

        # 3. Embed and upload Images & Captions in Batch
        if image_paths and image_captions:
            # Generate visual vectors from the image files (List[List[float]])
            image_vectors = self.embeddings.embed_images(image_paths)
            
            # Generate semantic vectors from the text captions (List[List[float]])
            caption_vectors = self.embeddings.embed_text_for_image_search(image_captions)
            
            image_payloads = [
                {
                    "attraction_id": attraction_id,
                    "name": entity.name,
                    "category": entity.category,
                    "district": entity.district,
                    "province": entity.province,
                    "image_path": img_path,
                    "caption": caption,
                }
                for img_path, caption in zip(image_paths, image_captions)
            ]

            # Combine into a list of dictionaries—one per point
            named_vectors_batch = [
                {
                    "visual": vis_vec,
                    "semantic": sem_vec,
                }
                for vis_vec, sem_vec in zip(image_vectors, caption_vectors)
            ]

            # Pass the list of point-vector dicts to upsert_batch
            self.qdrant.upsert_batch(
                collection_name="image_embeddings",
                vectors=named_vectors_batch,
                payloads=image_payloads,
            )

        print(f"Ingestion complete for '{entity.name}'!")