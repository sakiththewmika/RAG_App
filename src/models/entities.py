from dataclasses import dataclass, field
from typing import Optional


# --- Parent Base Class ---
@dataclass
class Attraction:
    name: str
    ticket_price: float = 0.00
    open_from: Optional[str] = None  # e.g. "08:00:00"
    open_to: Optional[str] = None  # e.g. "17:00:00"
    district: Optional[str] = None
    province: Optional[str] = None
    latitude: Optional[float] = None
    longitude: Optional[float] = None
    category: str = "attraction"
    id: Optional[int] = None  # Auto-populated after DB insertion


# --- Child Class 1: Waterfall ---
@dataclass
class Waterfall(Attraction):
    height: float = 0.0
    safe_for_swimming: bool = False
    trekking_difficulty: str = "Easy"

    def __post_init__(self):
        self.category = "waterfall"