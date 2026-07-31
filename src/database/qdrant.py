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
        """Initializes vector collections."""
        collections = {
            "text_embeddings": 384,
            "image_embeddings": 512,
        }
        for name, dim in collections.items():
            if not self.client.collection_exists(collection_name=name):
                self.client.create_collection(
                    collection_name=name,
                    vectors_config=models.VectorParams(
                        size=dim, distance=models.Distance.COSINE
                    ),
                )
                print(f"Qdrant Collection '{name}' created ({dim}d).")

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
            query_filter=query_filter,
            limit=limit,
            score_threshold=min_score,
        )

        return [
            {"id": hit.id, "score": hit.score, "payload": hit.payload}
            for hit in response.points
        ]