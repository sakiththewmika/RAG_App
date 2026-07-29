from dataclasses import dataclass, field
from typing import Any, Dict, List


@dataclass
class RetrievedContext:
    attraction_id: int
    name: str
    category: str
    district: str
    structured_details: Dict[str, Any]
    text_chunks: List[str] = field(default_factory=list)
    image_paths: List[str] = field(default_factory=list)
    similarity_score: float = 0.0