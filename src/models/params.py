from typing import Optional, Dict, Any
from pydantic import BaseModel, Field


class SearchParameters(BaseModel):
    category: Optional[str] = Field(
        default=None,
        description="Category of attraction such as waterfall, beach, wildlife, temple."
    )

    district: Optional[str] = Field(
        default=None,
        description="District, city, or location name."
    )

    max_ticket_price: Optional[float] = Field(
        default=None,
        description="Maximum ticket price if mentioned."
    )

    query_text: Optional[str] = Field(
        default=None,
        description="Semantic search text containing descriptive preferences, visual characteristics, or user intent."
    )


    def build_semantic_query(self) -> Optional[str]:
        """
        Builds the query that will be sent to Qdrant.
        Combines category information with descriptive semantic intent.
        """

        parts = []

        if self.category:
            parts.append(self.category)

        if self.query_text:
            parts.append(self.query_text)

        if parts:
            return " ".join(parts)

        return None


    def to_search_kwargs(self) -> Dict[str, Any]:
        """
        Converts extracted parameters into MultimodalRetriever.search() arguments.
        """

        kwargs = {
            "query_text": self.build_semantic_query(),

            "structured_category": self.category,

            "structured_conditions": None,

            "structured_params": None,

            "filters": None
        }


        conditions = []
        params = {}


        # SQL filter: district
        if self.district:
            conditions.append(
                "district = :district"
            )
            params["district"] = self.district


        # SQL filter: ticket price
        if self.max_ticket_price is not None:
            conditions.append(
                "ticket_price <= :price"
            )
            params["price"] = self.max_ticket_price


        if conditions:
            kwargs["structured_conditions"] = (
                " AND ".join(conditions)
            )

            kwargs["structured_params"] = params


        return kwargs