from collections import defaultdict
from typing import Dict, List, Optional, Any
from src.database.postgre import PostgreManager
from src.database.qdrant import QdrantManager
from src.embeddings.multimodal import MultimodalEmbeddings
from src.models.retrieval import RetrievedContext, ScoredChunk, ScoredImage


class MultimodalRetriever:
    def __init__(self):
        self.embeddings = MultimodalEmbeddings()
        self.postgres = PostgreManager()
        self.qdrant = QdrantManager()

    def search_text_to_text(self, query_text: str, top_k: int = 3, filter_dict: Optional[Dict[str, Any]] = None) -> List[RetrievedContext]:
        """Semantic search retrieving descriptions based on meaning."""
        query_vector = self.embeddings.embed_text(query_text)
        vector_hits = self.qdrant.search_similar_vectors(
            collection_name="text_embeddings",
            query_vector=query_vector,
            limit=top_k,
            filter_dict=filter_dict
        )
        print(f"Vector hits for text query '{query_text}': {vector_hits}")  # Debugging statement
        return self._hydrate_results(vector_hits, hit_type="text")

    def search_image_to_image(self, query_image_path: str, top_k: int = 3, filter_dict: Optional[Dict[str, Any]] = None) -> List[RetrievedContext]:
        """Identifies visually similar attractions using image embeddings."""
        query_vector = self.embeddings.embed_image(query_image_path)
        vector_hits = self.qdrant.search_similar_vectors(
            collection_name="image_embeddings",
            query_vector=query_vector,
            limit=top_k,
            filter_dict=filter_dict
        )
        print(f"Vector hits for image query '{query_image_path}': {vector_hits}")  # Debugging statement
        return self._hydrate_results(vector_hits, hit_type="image")

    def search_text_to_image(self, query_text: str, top_k: int = 3, filter_dict: Optional[Dict[str, Any]] = None) -> List[RetrievedContext]:
        """Searches for images similar to the provided text description."""
        query_vector = self.embeddings.embed_text_for_image_search(query_text)
        vector_hits = self.qdrant.search_similar_vectors(
            collection_name="image_embeddings",
            query_vector=query_vector,
            limit=top_k,
            filter_dict=filter_dict
        )
        print(f"Vector hits for image query '{query_text}': {vector_hits}")  # Debugging statement
        return self._hydrate_results(vector_hits, hit_type="image")

    def search(
        self, 
        query_text: Optional[str] = None, 
        query_image_path: Optional[str] = None, 
        top_k: int = 3, 
        filters: Optional[Dict[str, Any]] = None
    ) -> List[RetrievedContext]:
        """Combines structured filters, semantic text descriptions, and images."""
        all_vector_hits = []

        if query_text:
            all_vector_hits.extend(self.search_text_to_text(query_text=query_text, top_k=top_k, filter_dict=filters))
            all_vector_hits.extend(self.search_text_to_image(query_text=query_text, top_k=top_k, filter_dict=filters))

        if query_image_path:
            all_vector_hits.extend(self.search_image_to_image(query_image_path=query_image_path, top_k=top_k, filter_dict=filters))

        return self._hydrate_results(all_vector_hits, hit_type="hybrid")

    def _hydrate_results(self, vector_hits: List[Dict[str, Any]], hit_type: str) -> List[RetrievedContext]:
        """Maps vector search hits back to SQL metadata, preserving all chunks."""
        if not vector_hits:
            return []

        # Use defaultdicts to store multiple chunks/images per attraction_id
        text_by_id: Dict[int, List[ScoredChunk]] = defaultdict(list)
        image_by_id: Dict[int, List[ScoredImage]] = defaultdict(list)
        postgres_payload: Dict[str, list[int]] = defaultdict(list)

        # 1. Group payloads by ID without discarding duplicates
        for hit in vector_hits:
            payload = hit.get("payload", {})
            attr_id = payload.get("attraction_id")
            category = payload.get("category", "attraction")
            score = hit.get("score", 0.0)
            current_hit_type = hit.get("hit_type", hit_type)

            if not attr_id:
                continue
                
            if attr_id not in postgres_payload[category]:
                postgres_payload[category].append(attr_id)

            if current_hit_type == "text":
                text_by_id[attr_id].append(ScoredChunk(text=payload.get("text", ""), score=score))
            elif current_hit_type == "image":
                image_by_id[attr_id].append(ScoredImage(image_path=payload.get("image_path", ""), score=score))

        if not postgres_payload:
            return []

        print(f"Postgres payload for hydration: {postgres_payload}")  # Debugging statement
        print(f"Text hits by ID: {text_by_id}")  # Debugging statement
        print(f"Image hits by ID: {image_by_id}")  # Debugging statement

        # 2. Fetch Structured Metadata
        sql_records = self.postgres.fetch_dynamic_sql_metadata(dict(postgres_payload))
        records_list = sql_records.values() if isinstance(sql_records, dict) else sql_records

        # 3. Construct Final Context Objects
        retrieved_contexts = []
        for record in records_list:
            attr_id = record["id"]
            
            chunks = text_by_id.get(attr_id, [])
            images = image_by_id.get(attr_id, [])
            
            # Get highest score across both modalities for this specific attraction
            max_text_score = max((c.score for c in chunks), default=0.0)
            max_image_score = max((i.score for i in images), default=0.0)

            retrieved_contexts.append(
                RetrievedContext(
                    attraction_id=attr_id,
                    name=record.get("name", "Unknown"),
                    category=record.get("category", "attraction"),
                    district=record.get("district", "N/A"),
                    structured_details=record,
                    text_chunks=chunks,
                    image_paths=images,
                    max_similarity_score=max(max_text_score, max_image_score),
                )
            )

        # Sort combined results by highest similarity score descending
        return sorted(retrieved_contexts, key=lambda x: x.max_similarity_score, reverse=True)