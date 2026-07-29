from src.database.postgre import PostgreManager
from src.database.qdrant import QdrantManager
from src.embeddings.multimodal import MultimodalEmbeddings
from src.models.entities import Waterfall


class IngestionPipeline:

    def __init__(self):
        self.embeddings = MultimodalEmbeddings()
        self.postgres = PostgreManager()
        self.qdrant = QdrantManager()

        # Ensure infrastructure is ready
        self.postgres.create_tables()
        self.qdrant.init_collections()

    def ingest_waterfall(
        self,
        waterfall: Waterfall,
        text_descriptions: list[str],
        image_paths: list[str] = None,
    ):
        """Processes and stores a complete waterfall entry across PostgreSQL and Qdrant."""
        # 1. Save structured data to PostgreSQL to obtain parent attraction_id
        attraction_id = self.postgres.insert_waterfall(waterfall)

        # 2. Embed and upload Text Chunks (384d)
        if text_descriptions:
            text_vectors = [
                self.embeddings.embed_text(desc) for desc in text_descriptions
            ]
            text_payloads = [
                {
                    "attraction_id": attraction_id,
                    "name": waterfall.name,
                    "category": waterfall.category,
                    "text": desc,
                }
                for desc in text_descriptions
            ]

            self.qdrant.upsert_batch(
                collection_name="text_embeddings",
                vectors=text_vectors,
                payloads=text_payloads,
            )

        # 3. Embed and upload Images (512d)
        if image_paths:
            image_vectors = [
                self.embeddings.embed_image(img_path)
                for img_path in image_paths
            ]
            image_payloads = [
                {
                    "attraction_id": attraction_id,
                    "name": waterfall.name,
                    "category": waterfall.category,
                    "image_path": img_path,
                }
                for img_path in image_paths
            ]

            self.qdrant.upsert_batch(
                collection_name="image_embeddings",
                vectors=image_vectors,
                payloads=image_payloads,
            )

        print(f"Ingestion complete for '{waterfall.name}'!")