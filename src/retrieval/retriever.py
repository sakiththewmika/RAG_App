from collections import defaultdict
from typing import Dict, List, Tuple
from src.database.postgre import PostgreManager
from src.database.qdrant import QdrantManager
from src.embeddings.multimodal import MultimodalEmbeddings
from src.models.retrieval import RetrievedContext, ScoredChunk, ScoredImage


class MultimodalRetriever:

    def __init__(self):
        self.embeddings = MultimodalEmbeddings()
        self.postgres = PostgreManager()
        self.qdrant = QdrantManager()

    # Private method to perform text search on text embeddings collection and return Dict[str, list[(int, ScoredChunk)]]
    def _text_search(self, query_text: str, top_k: int = 3) -> Dict[str, List[Tuple[int, ScoredChunk]]]:
        query_vector = self.embeddings.embed_text(query_text)
        vector_hits = self.qdrant.search_similar_vectors(
            collection_name="text_embeddings",
            query_vector=query_vector,
            limit=top_k,
        )

        if not vector_hits:
            return {}

        hits_by_category: Dict[str, List[Tuple[int, ScoredChunk]]] = {}

        for hit in vector_hits:
            payload = hit.get("payload", {})
            attr_id = payload.get("attraction_id")
            category = payload.get("category", "attraction")
            chunk_text = payload.get("text", "")
            score = hit.get("score", 0.0)

            if attr_id:
                category_list = hits_by_category.setdefault(category, [])
                
                # Check for duplicate attraction_ids without making new objects
                if not any(existing_id == attr_id for existing_id, _ in category_list):
                    new_chunk = ScoredChunk(text=chunk_text, score=score)
                    category_list.append((attr_id, new_chunk))

        return hits_by_category

    # Private method to perform image search on image embeddings collection and return Dict[str, list[(int, ScoredImage)]]
    def _image_search(self, query_image_path: str, top_k: int = 3) -> Dict[str, List[Tuple[int, ScoredImage]]]:
        query_vector = self.embeddings.embed_image(query_image_path)
        vector_hits = self.qdrant.search_similar_vectors(
            collection_name="image_embeddings",
            query_vector=query_vector,
            limit=top_k,
        )

        if not vector_hits:
            return {}

        hits_by_category: Dict[str, List[Tuple[int, ScoredImage]]] = {}

        for hit in vector_hits:
            payload = hit.get("payload", {})
            attr_id = payload.get("attraction_id")
            category = payload.get("category", "attraction")
            image_path = payload.get("image_path", "")
            score = hit.get("score", 0.0)

            if attr_id:
                category_list = hits_by_category.setdefault(category, [])
                
                # Check for duplicate attraction_ids without making new objects
                if not any(existing_id == attr_id for existing_id, _ in category_list):
                    new_image = ScoredImage(image_path=image_path, score=score)
                    category_list.append((attr_id, new_image))

        return hits_by_category

    # Public method to perform text search and return a list of RetrievedContext objects
    def text_search(self, query_text: str, top_k: int = 3) -> List[RetrievedContext]:
        
                # 1. Gather raw vector hits
                text_hits = self._text_search(query_text, top_k) if query_text else {}
        
                # 2. Map data for O(1) lookups and track unique IDs for SQL query
                text_by_id: Dict[int, List[ScoredChunk]] = defaultdict(list)
                
                # This matches the expected Dict[str, list[int]] type hint for Postgres
                postgres_payload: Dict[str, list[int]] = defaultdict(list)
        
                # Process text hits
                for category, item_list in text_hits.items():
                    for attr_id, chunk in item_list:
                        text_by_id[attr_id].append(chunk)
                        if attr_id not in postgres_payload[category]:
                            postgres_payload[category].append(attr_id)
        
                if not postgres_payload:
                    return []
        
                # 3. Hydrate metadata using the corrected payload structure
                sql_records = self.postgres.fetch_dynamic_sql_metadata(dict(postgres_payload))
                
                # Ensure we can handle either a list of dicts or a dict of dicts from Postgres
                records_list = sql_records.values() if isinstance(sql_records, dict) else sql_records
        
                # 4. Build retrieved contexts utilizing efficient O(1) lookups
                retrieved_contexts = []
                for record in records_list:
                    attr_id = record["id"]
                    category = record.get("category", "attraction")
                    
                    # Instantly look up matching text chunks by key
                    text_chunks = text_by_id.get(attr_id, [])

                    # Memory-efficient inline max score calculation using a generator
                    max_score = max((c.score for c in text_chunks), default=0.0)

                    retrieved_contexts.append(
                        RetrievedContext(
                            attraction_id=attr_id,
                            name=record.get("name", "Unknown"),
                            category=category,
                            district=record.get("district", "N/A"),
                            structured_details=record,
                            text_chunks=text_chunks,
                            image_paths=[],
                            max_similarity_score=max_score,
                        )
                    )
        
                return retrieved_contexts

    # Public method to perform image search and return a list of RetrievedContext objects
    def image_search(self, query_image_path: str, top_k: int = 3) -> List[RetrievedContext]:
        # 1. Gather raw vector hits
        image_hits = self._image_search(query_image_path, top_k) if query_image_path else {}

        # 2. Map data for O(1) lookups and track unique IDs for SQL query
        image_by_id: Dict[int, List[ScoredImage]] = defaultdict(list)
        
        # This matches the expected Dict[str, list[int]] type hint for Postgres
        postgres_payload: Dict[str, list[int]] = defaultdict(list)

        # Process image hits
        for category, item_list in image_hits.items():
            for attr_id, img in item_list:
                image_by_id[attr_id].append(img)
                if attr_id not in postgres_payload[category]:
                    postgres_payload[category].append(attr_id)

        if not postgres_payload:
            return []

        # 3. Hydrate metadata using the corrected payload structure
        sql_records = self.postgres.fetch_dynamic_sql_metadata(dict(postgres_payload))
        
        # Ensure we can handle either a list of dicts or a dict of dicts from Postgres
        records_list = sql_records.values() if isinstance(sql_records, dict) else sql_records

        # 4. Build retrieved contexts utilizing efficient O(1) lookups
        retrieved_contexts = []
        for record in records_list:
            attr_id = record["id"]
            category = record.get("category", "attraction")
            
            # Instantly get arrays without looping through all results again
            image_paths = image_by_id.get(attr_id, [])

            # Memory-efficient inline max score calculation using a generator
            max_score = max((i.score for i in image_paths), default=0.0)

            retrieved_contexts.append(
                RetrievedContext(
                    attraction_id=attr_id,
                    name=record.get("name", "Unknown"),
                    category=category,
                    district=record.get("district", "N/A"),
                    structured_details=record,
                    text_chunks=[],
                    image_paths=image_paths,
                    max_similarity_score=max_score,
                )
            )

        return retrieved_contexts


    # Public method to perform multimodal search and return a list of RetrievedContext objects
    # def multimodal_search(
    #     self, query_text: str = None, query_image_path: str = None, top_k: int = 3
    # ) -> List[RetrievedContext]:
        
    #     # 1. Gather raw vector hits
    #     text_hits = self._text_search(query_text, top_k) if query_text else {}
    #     image_hits = self._image_search(query_image_path, top_k) if query_image_path else {}

    #     # 2. Map data for O(1) lookups and track unique IDs for SQL query
    #     text_by_id: Dict[int, List[ScoredChunk]] = defaultdict(list)
    #     image_by_id: Dict[int, List[ScoredImage]] = defaultdict(list)
        
    #     # This matches the expected Dict[str, list[int]] type hint for Postgres
    #     postgres_payload: Dict[str, list[int]] = defaultdict(list)

    #     # Process text hits
    #     for category, item_list in text_hits.items():
    #         for attr_id, chunk in item_list:
    #             text_by_id[attr_id].append(chunk)
    #             if attr_id not in postgres_payload[category]:
    #                 postgres_payload[category].append(attr_id)

    #     # Process image hits
    #     for category, item_list in image_hits.items():
    #         for attr_id, img in item_list:
    #             image_by_id[attr_id].append(img)
    #             if attr_id not in postgres_payload[category]:
    #                 postgres_payload[category].append(attr_id)

    #     if not postgres_payload:
    #         return []

    #     # 3. Hydrate metadata using the corrected payload structure
    #     sql_records = self.postgres.fetch_dynamic_sql_metadata(dict(postgres_payload))
        
    #     # Ensure we can handle either a list of dicts or a dict of dicts from Postgres
    #     records_list = sql_records.values() if isinstance(sql_records, dict) else sql_records

    #     # 4. Build retrieved contexts utilizing efficient O(1) lookups
    #     retrieved_contexts = []
    #     for record in records_list:
    #         attr_id = record["id"]
    #         category = record.get("category", "attraction")
            
    #         # Instantly get arrays without looping through all results again
    #         text_chunks = text_by_id.get(attr_id, [])
    #         image_paths = image_by_id.get(attr_id, [])

    #         # Safely calculate max similarity score
    #         all_scores = [c.score for c in text_chunks] + [i.score for i in image_paths]
    #         max_score = max(all_scores, default=0.0)

    #         retrieved_contexts.append(
    #             RetrievedContext(
    #                 attraction_id=attr_id,
    #                 name=record.get("name", "Unknown"),
    #                 category=category,
    #                 district=record.get("district", "N/A"),
    #                 structured_details=record,
    #                 text_chunks=text_chunks,
    #                 image_paths=image_paths,
    #                 max_similarity_score=max_score,
    #             )
    #         )

    #     return retrieved_contexts
