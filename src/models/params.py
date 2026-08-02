from typing import Optional, Dict, Any
from pydantic import BaseModel, Field
from src.models.entities import CategoryEnum, DifficultyLevelEnum, DistrictEnum, ProvinceEnum

class SearchParameters(BaseModel):
    category: Optional[CategoryEnum] = Field(
        default=None,
        description="Category of attraction (e.g., waterfall, beach, national_park, historical_site, mountain)."
    )

    district: Optional[DistrictEnum] = Field(
        default=None,
        description="Sri Lankan District name if specified (e.g., Kandy, Nuwara Eliya, Galle, Badulla)."
    )

    province: Optional[ProvinceEnum] = Field(
        default=None,
        description="Sri Lankan Province name if specified (e.g., Central, Southern, Western, Uva)."
    )

    max_ticket_price: Optional[float] = Field(
        default=None,
        description="Maximum ticket price in LKR if mentioned in the query."
    )

    # Sub-category Specific Filters
    trekking_difficulty: Optional[DifficultyLevelEnum] = Field(
        default=None,
        description="Difficulty level for hikes or waterfalls (Easy, Moderate, Hard, Expert)."
    )

    safe_for_swimming: Optional[bool] = Field(
        default=None,
        description="Whether the user explicitly requests safe swimming locations."
    )

    unesco_world_heritage: Optional[bool] = Field(
        default=None,
        description="Set to true if user mentions UNESCO heritage sites."
    )

    query_text: Optional[str] = Field(
        default=None,
        description="Semantic search text describing preferences, visual characteristics, or natural language intent."
    )

    def build_semantic_query(self) -> Optional[str]:
        """
        Combines category and semantic text into a clean string for vector embedding models.
        """
        parts = []
        if self.category:
            parts.append(self.category.value)
        if self.query_text:
            parts.append(self.query_text)

        return " ".join(parts) if parts else None

    def build_qdrant_payload_filters(self) -> Dict[str, Any]:
        """
        Generates clean string key-value pairs for filtering Qdrant payloads.
        """
        qdrant_filters = {}
        if self.category:
            qdrant_filters["category"] = self.category.value
        if self.district:
            qdrant_filters["district"] = self.district.value
        if self.province:
            qdrant_filters["province"] = self.province.value
        return qdrant_filters

    def to_search_kwargs(self) -> Dict[str, Any]:
        """
        Converts extracted parameters into SQL conditions, parameters, and Qdrant kwargs.
        """
        conditions = []
        params = {}

        # 1. Base Class SQL Filters (Attraction level)
        if self.category:
            conditions.append("category = :category")
            params["category"] = self.category.name

        if self.district:
            conditions.append("district = :district")
            params["district"] = self.district.name

        if self.province:
            conditions.append("province = :province")
            params["province"] = self.province.name

        if self.max_ticket_price is not None:
            conditions.append("ticket_price <= :max_price")
            params["max_price"] = self.max_ticket_price

        # 2. Specific Sub-table SQL Filters
        if self.trekking_difficulty:
            # Handles both Waterfall and Mountain subclasses
            conditions.append("(trekking_difficulty = :diff OR trek_difficulty = :diff)")
            params["diff"] = self.trekking_difficulty.name

        if self.safe_for_swimming is not None:
            conditions.append("safe_for_swimming = :swimming")
            params["swimming"] = self.safe_for_swimming

        if self.unesco_world_heritage is not None:
            conditions.append("unesco_world_heritage = :unesco")
            params["unesco"] = self.unesco_world_heritage

        # Formatting outputs for MultimodalRetriever
        return {
            "query_text": self.build_semantic_query(),
            "structured_category": self.category.name if self.category else None,
            "structured_conditions": " AND ".join(conditions) if conditions else None,
            "structured_params": params if params else None,
            "filters": self.build_qdrant_payload_filters(),
        }