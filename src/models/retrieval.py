from dataclasses import dataclass, field
import enum
from typing import Any, Dict, List, Optional
from src.models.entities import CategoryEnum, DistrictEnum, ProvinceEnum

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
    category: CategoryEnum | str
    district: Optional[DistrictEnum | str] = None
    province: Optional[ProvinceEnum | str] = None
    structured_details: Dict[str, Any] = field(default_factory=dict)
    text_chunks: List[ScoredChunk] = field(default_factory=list)
    image_paths: List[ScoredImage] = field(default_factory=list)
    max_similarity_score: float = 0.0

    def get_category_str(self) -> str:
        """Returns the raw string value of category whether it's an Enum or str."""
        return self.category.value if isinstance(self.category, enum.Enum) else str(self.category)

    def get_district_str(self) -> Optional[str]:
        if self.district is None:
            return None
        return self.district.value if isinstance(self.district, enum.Enum) else str(self.district)

    def get_province_str(self) -> Optional[str]:
        if self.province is None:
            return None
        return self.province.value if isinstance(self.province, enum.Enum) else str(self.province)