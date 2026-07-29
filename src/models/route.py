from typing import Optional
from pydantic import BaseModel, Field

class QueryFilters(BaseModel):
    category: Optional[str] = Field(None, description="Category of attraction")
    district: Optional[str] = Field(None, description="District or city name")
    max_ticket_price: Optional[float] = Field(None, description="Maximum price limit")

class QueryRoute(BaseModel):
    search_type: str = Field(description="'structured', 'semantic', 'image', or 'hybrid'")
    filters: QueryFilters
    search_text: str = Field(description="Extracted descriptive/semantic search text")