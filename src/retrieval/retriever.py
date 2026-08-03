from collections import defaultdict
from typing import Any, Dict, List, Optional
from src.database.postgre import PostgreManager
from src.database.qdrant import QdrantManager
from src.embeddings.multimodal import MultimodalEmbeddings
from src.models.entities import CategoryEnum, DistrictEnum, ProvinceEnum
from src.models.retrieval import RetrievedContext, ScoredChunk, ScoredImage


class MultimodalRetriever:
    TEXT_WEIGHT = 0.7
    IMAGE_WEIGHT = 0.3
    SQL_BASELINE = 0.20

    def __init__(self):
        self.embeddings = MultimodalEmbeddings()
        self.postgres = PostgreManager()
        self.qdrant = QdrantManager()

    def _enum_to_value(self, value: Any) -> Any:
        if hasattr(value, "value"):
            return value.value
        return value

    def _normalize_record(self, record: Dict[str, Any]) -> Dict[str, Any]:
        normalized_record = dict(record)
        for key in ("category", "district", "province"):
            if key in normalized_record:
                normalized_record[key] = self._enum_to_value(normalized_record[key])
        return normalized_record

    def _normalize_context_value(self, value: Any) -> Any:
        if isinstance(value, (CategoryEnum, DistrictEnum, ProvinceEnum)):
            return value.value
        return self._enum_to_value(value)

    def search_structured(
        self, category: str, conditions: str, params: dict
    ) -> List[RetrievedContext]:
        """Retrieves factual information strictly from the relational SQL database."""
        sql_rows = self.postgres.structured_search(
            category=category, conditions=conditions, params=params
        )

        results = []
        for row in sql_rows:
            normalized_row = self._normalize_record(row)
            results.append(
                RetrievedContext(
                    attraction_id=normalized_row.get("id"),
                    name=normalized_row.get("name", "Unknown"),
                    category=self._normalize_context_value(normalized_row.get("category", category)),
                    district=self._normalize_context_value(normalized_row.get("district", "N/A")),
                    province=self._normalize_context_value(normalized_row.get("province")),
                    structured_details=normalized_row,
                    text_chunks=[],
                    image_paths=[],
                    max_similarity_score=1.0,  # Factual SQL matches receive maximum score
                )
            )
        return results

    def search_text_to_text(
        self,
        query_text: str,
        top_k: int = 3,
        filter_dict: Optional[Dict[str, Any]] = None,
        min_score: Optional[float] = 0.50,
    ) -> List[Dict[str, Any]]:
        """Retrieves text vector hits from Qdrant."""
        query_vector = self.embeddings.embed_texts([query_text])[0]

        hits = self.qdrant.search_similar_vectors(
            collection_name="text_embeddings",
            query_vector=query_vector,
            limit=top_k,
            filter_dict=filter_dict,
            min_score=min_score,
        )
        for hit in hits:
            hit["hit_type"] = "text"
        return hits

    def search_image_to_image(
        self,
        query_image_path: str,
        top_k: int = 3,
        filter_dict: Optional[Dict[str, Any]] = None,
        min_score: Optional[float] = 0.30,
    ) -> List[Dict[str, Any]]:
        """Identifies visually similar attractions using image embeddings."""
        query_vector = self.embeddings.embed_images([query_image_path])[0]

        # Target the 'visual' named vector
        hits = self.qdrant.search_similar_vectors(
            collection_name="image_embeddings",
            query_vector=query_vector,
            vector_name="visual",
            limit=top_k,
            filter_dict=filter_dict,
            min_score=min_score,
        )
        for hit in hits:
            hit["hit_type"] = "image"
        return hits

    def search_text_to_image(
        self,
        query_text: str,
        top_k: int = 3,
        filter_dict: Optional[Dict[str, Any]] = None,
        min_score: Optional[float] = 0.30,
    ) -> List[Dict[str, Any]]:
        """Searches for images similar to the provided text query."""
        query_vector = self.embeddings.embed_text_for_image_search(
            [query_text]
        )[0]

        # Target the 'semantic' named vector
        hits = self.qdrant.search_similar_vectors(
            collection_name="image_embeddings",
            query_vector=query_vector,
            vector_name="semantic",
            limit=top_k,
            filter_dict=filter_dict,
            min_score=min_score,
        )
        for hit in hits:
            hit["hit_type"] = "image"
        return hits

    def search(
        self,
        query_text: Optional[str] = None,
        query_image_path: Optional[str] = None,
        structured_category: Optional[str] = None,
        structured_conditions: Optional[str] = None,
        structured_params: Optional[dict] = None,
        top_k: int = 3,
        filters: Optional[Dict[str, Any]] = None,
        min_text_score: float = 0.40,
        min_image_score: float = 0.20,
        max_chunks_per_item: int = 3,
    ) -> List[RetrievedContext]:
        """Unified workflow combining SQL filters, semantic search, and image retrieval."""
        sql_results = []
        candidate_ids = None

        # 1. Structured SQL Search (Pre-filter generation)
        if structured_category and structured_conditions and structured_params:
            sql_results = self.search_structured(
                category=structured_category, 
                conditions=structured_conditions, 
                params=structured_params
            )
            candidate_ids = [res.attraction_id for res in sql_results]

            # If SQL search returns empty, abort early (Strict filtering requirement)
            if not candidate_ids:
                return []

        # 2. Setup active filters restricting vector search to SQL candidate IDs
        active_filters = filters.copy() if filters else {}
        if candidate_ids is not None:
            # Passes candidate_ids so QdrantManager can strictly limit the vector search scope
            active_filters["attraction_id"] = candidate_ids

        # 3. Vector Database Searches
        raw_vector_hits = []

        if query_text:
            raw_vector_hits.extend(
                self.search_text_to_text(
                    query_text=query_text,
                    top_k=top_k,
                    filter_dict=active_filters,
                    min_score=min_text_score,
                )
            )
            raw_vector_hits.extend(
                self.search_text_to_image(
                    query_text=query_text,
                    top_k=top_k,
                    filter_dict=active_filters,
                    min_score=min_image_score,
                )
            )

        if query_image_path:
            raw_vector_hits.extend(
                self.search_image_to_image(
                    query_image_path=query_image_path,
                    top_k=top_k,
                    filter_dict=active_filters,
                    min_score=min_image_score,
                )
            )

        # 4. Merge Results & Re-rank
        return self._hydrate_results(
            vector_hits=raw_vector_hits,
            sql_results=sql_results,
            max_chunks_per_item=max_chunks_per_item,
            query_text_exists=bool(query_text)
        )

    def _hydrate_results(
        self, 
        vector_hits: List[Dict[str, Any]], 
        sql_results: List[RetrievedContext], 
        max_chunks_per_item: int,
        query_text_exists: bool
    ) -> List[RetrievedContext]:
        """Maps vector hits to SQL metadata, removes duplicates, enforces chunk limits, and computes hybrid scores."""
        
        text_by_id: Dict[int, List[ScoredChunk]] = defaultdict(list)
        image_by_id: Dict[int, List[ScoredImage]] = defaultdict(list)
        postgres_payload: Dict[str, List[int]] = defaultdict(list)
        
        # Deduplication Tracking
        seen_texts: Dict[int, set] = defaultdict(set)
        seen_images: Dict[int, set] = defaultdict(set)

        # 1. Group Vector Payloads by ID (Ignoring Duplicates)
        for hit in vector_hits:
            payload = hit.get("payload", {})
            attr_id = payload.get("attraction_id")
            category = payload.get("category", "attraction")
            score = hit.get("score", 0.0)
            hit_type = hit.get("hit_type", "text")

            # Fixed `if not attr_id:` -> `if attr_id is None:`
            if attr_id is None:
                continue

            if attr_id not in postgres_payload[category]:
                postgres_payload[category].append(attr_id)

            if hit_type == "text":
                text_content = payload.get("text", "")
                if text_content and text_content not in seen_texts[attr_id]:
                    seen_texts[attr_id].add(text_content)
                    text_by_id[attr_id].append(ScoredChunk(text=text_content, score=score))
                    
            elif hit_type == "image":
                img_path = payload.get("image_path", "")
                if img_path and img_path not in seen_images[attr_id]:
                    seen_images[attr_id].add(img_path)
                    image_by_id[attr_id].append(ScoredImage(image_path=img_path, score=score))

        # 2. Establish Base SQL Dictionary
        sql_records_dict = {}
        
        # Merge pre-existing structured results (ensures SQL-only hits survive)
        for res in sql_results:
            sql_records_dict[res.attraction_id] = res.structured_details

        # Fetch missing SQL metadata for attractions found *only* via vector search
        if postgres_payload:
            fetched_records = self.postgres.fetch_dynamic_sql_metadata(dict(postgres_payload))
            fetched_list = fetched_records.values() if isinstance(fetched_records, dict) else fetched_records
            for record in fetched_list:
                sql_records_dict[record["id"]] = record

        # 3. Compile Unified Contexts with Intelligent Hybrid Scoring
        retrieved_contexts = []
        if query_text_exists:
            all_candidate_ids = (
                set(text_by_id.keys())
                |
                set(image_by_id.keys())
            )
        else:
            all_candidate_ids = set(sql_records_dict.keys())

        for attr_id in all_candidate_ids:
            record = sql_records_dict.get(attr_id, {})
            normalized_record = self._normalize_record(record)

            # Sort and Limit the number of chunks/images to `max_chunks_per_item`
            chunks = sorted(text_by_id.get(attr_id, []), key=lambda c: c.score, reverse=True)[:max_chunks_per_item]
            images = sorted(image_by_id.get(attr_id, []), key=lambda i: i.score, reverse=True)[:max_chunks_per_item]

            max_text_score = max((c.score for c in chunks), default=0.0)
            max_image_score = max((i.score for i in images), default=0.0)

            hybrid_score = self._calculate_score(
                max_text_score,
                max_image_score
            )

            retrieved_contexts.append(
                RetrievedContext(
                    attraction_id=attr_id,
                    name=normalized_record.get("name", "Unknown"),
                    category=self._normalize_context_value(normalized_record.get("category", "attraction")),
                    district=self._normalize_context_value(normalized_record.get("district", "N/A")),
                    province=self._normalize_context_value(normalized_record.get("province")),
                    structured_details=normalized_record,
                    text_chunks=chunks,
                    image_paths=images,
                    max_similarity_score=hybrid_score,
                )
            )

        # 4. Final Re-Rank
        return sorted(retrieved_contexts, key=lambda x: x.max_similarity_score, reverse=True)

    def _calculate_score(self, max_text_score: float, max_image_score: float) -> float:
        if max_text_score > 0 or max_image_score > 0:
            hybrid_score = (
                self.TEXT_WEIGHT * max_text_score +
                self.IMAGE_WEIGHT * max_image_score
            )
        else:
            hybrid_score = self.SQL_BASELINE

        return hybrid_score