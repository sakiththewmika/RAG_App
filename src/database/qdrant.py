import os
import uuid
from typing import Any, Dict, List, Optional
from qdrant_client import QdrantClient, models
import dotenv

dotenv.load_dotenv()  # Load environment variables from .env file

class QdrantManager:

    def __init__(self):
        host = os.getenv("QDRANT_HOST", "localhost")
        port = int(os.getenv("QDRANT_PORT", 6333))
        self.client = QdrantClient(host=host, port=port)

    def init_collections(self) -> None:
        """Initializes vector collections with Named Vectors support."""
        
        # 1. Text Embeddings Collection (Single 384d vector)
        if not self.client.collection_exists(collection_name="text_embeddings"):
            self.client.create_collection(
                collection_name="text_embeddings",
                vectors_config=models.VectorParams(
                    size=384, 
                    distance=models.Distance.COSINE
                ),
            )
            print("Qdrant Collection 'text_embeddings' created (384d).")

        # 2. Image Embeddings Collection (Named Vectors: 'visual' + 'semantic')
        if not self.client.collection_exists(collection_name="image_embeddings"):
            self.client.create_collection(
                collection_name="image_embeddings",
                vectors_config={
                    "visual": models.VectorParams(
                        size=512, 
                        distance=models.Distance.COSINE
                    ),
                    "semantic": models.VectorParams(
                        size=512, 
                        distance=models.Distance.COSINE
                    ),
                },
            )
            print("Qdrant Collection 'image_embeddings' created with Named Vectors ('visual' & 'semantic' @ 512d).")

    def upsert_batch(
        self,
        collection_name: str,
        vectors: List[List[float]],
        payloads: List[Dict[str, Any]],
        ids: Optional[List[str]] = None,
    ) -> None:
        if ids is None:
            ids = [str(uuid.uuid4()) for _ in vectors]

        points = [
            models.PointStruct(id=point_id, vector=vector, payload=payload)
            for point_id, vector, payload in zip(ids, vectors, payloads)
        ]

        self.client.upsert(collection_name=collection_name, points=points)
        print(
            f"Upserted {len(points)} vector(s) into Qdrant collection '{collection_name}'."
        )

    def search_similar_vectors(
        self,
        collection_name: str,
        query_vector: List[float],
        limit: int = 3,
        vector_name: Optional[str] = None,
        filter_dict: Optional[Dict[str, Any]] = None,
        min_score: Optional[float] = None,
    ) -> List[Dict[str, Any]]:
        query_filter = None
        if filter_dict:
            must_conditions = []
            for key, val in filter_dict.items():
                # Check if the filter value is a list (e.g., candidate IDs)
                if isinstance(val, list):
                    match_condition = models.MatchAny(any=val)
                else:
                    match_condition = models.MatchValue(value=val)
                
                must_conditions.append(
                    models.FieldCondition(key=key, match=match_condition)
                )
            
            query_filter = models.Filter(must=must_conditions)

        response = self.client.query_points(
            collection_name=collection_name,
            query=query_vector,
            using=vector_name,
            query_filter=query_filter,
            limit=limit,
            score_threshold=min_score,
        )

        return [
            {"id": hit.id, "score": hit.score, "payload": hit.payload}
            for hit in response.points
        ]