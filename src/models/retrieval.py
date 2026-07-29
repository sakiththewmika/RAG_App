from dataclasses import dataclass, field
from typing import Any, Dict, List

@dataclass
class ScoredChunk:
    text: str
    score: float

@dataclass
class ScoredImage:
    image_path: str
    score: float

@dataclass
class RetrievedContext:
    attraction_id: int
    name: str
    category: str
    district: str
    structured_details: Dict[str, Any]
    text_chunks: List[ScoredChunk] = field(default_factory=list)
    image_paths: List[ScoredImage] = field(default_factory=list)
    max_similarity_score: float = 0.0