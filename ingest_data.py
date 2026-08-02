import os
import json
from enum import Enum
from src.ingestion.pipeline import IngestionPipeline
from src.models.entities import (
    Attraction,
    Beach,
    CategoryEnum,
    DistrictEnum,
    DifficultyLevelEnum,
    HistoricalSite,
    HistoricalEraEnum,
    Mountain,
    NationalPark,
    ProvinceEnum,
    ReligiousAffiliationEnum,
    SandTypeEnum,
    Waterfall,
)

# Map your JSON filenames to the correct SQLAlchemy Class
CATEGORY_MODELS = {
    "waterfalls": Waterfall,
    "national_parks": NationalPark,
    "historical_sites": HistoricalSite,
    "mountains": Mountain,
    "beaches": Beach,
}


def _coerce_enum(enum_class: type[Enum], value, *, aliases: dict[str, Enum] | None = None):
    """Convert raw JSON values into SQLAlchemy-friendly Enum members."""
    if value is None:
        return None

    if isinstance(value, enum_class):
        return value

    if aliases:
        alias = aliases.get(str(value).strip().lower())
        if alias is not None:
            return alias

    try:
        return enum_class(value)
    except ValueError:
        normalized_value = str(value).strip().lower()

        for member in enum_class:
            if member.value.lower() == normalized_value or member.name.lower() == normalized_value:
                return member

    return value


def _prepare_entity_attributes(model_class: type[Attraction], attributes: dict) -> dict:
    """Normalize incoming JSON attributes for the target SQLAlchemy model."""
    prepared_attributes = dict(attributes)

    category_identity = getattr(model_class, "__mapper_args__", {}).get("polymorphic_identity")
    if category_identity is not None and prepared_attributes.get("category") is None:
        prepared_attributes["category"] = category_identity

    if "district" in prepared_attributes:
        prepared_attributes["district"] = _coerce_enum(DistrictEnum, prepared_attributes["district"])

    if "province" in prepared_attributes:
        prepared_attributes["province"] = _coerce_enum(ProvinceEnum, prepared_attributes["province"])

    if "trekking_difficulty" in prepared_attributes:
        prepared_attributes["trekking_difficulty"] = _coerce_enum(
            DifficultyLevelEnum,
            prepared_attributes["trekking_difficulty"],
            aliases={
                "easy": DifficultyLevelEnum.EASY,
                "medium": DifficultyLevelEnum.MODERATE,
                "moderate": DifficultyLevelEnum.MODERATE,
                "hard": DifficultyLevelEnum.HARD,
                "expert": DifficultyLevelEnum.EXPERT,
            },
        )

    if "trek_difficulty" in prepared_attributes:
        prepared_attributes["trek_difficulty"] = _coerce_enum(
            DifficultyLevelEnum,
            prepared_attributes["trek_difficulty"],
            aliases={
                "easy": DifficultyLevelEnum.EASY,
                "medium": DifficultyLevelEnum.MODERATE,
                "moderate": DifficultyLevelEnum.MODERATE,
                "hard": DifficultyLevelEnum.HARD,
                "expert": DifficultyLevelEnum.EXPERT,
            },
        )

    if "built_era" in prepared_attributes:
        prepared_attributes["built_era"] = _coerce_enum(HistoricalEraEnum, prepared_attributes["built_era"])

    if "religious_affiliation" in prepared_attributes:
        prepared_attributes["religious_affiliation"] = _coerce_enum(
            ReligiousAffiliationEnum,
            prepared_attributes["religious_affiliation"],
        )

    if "sand_type" in prepared_attributes:
        prepared_attributes["sand_type"] = _coerce_enum(SandTypeEnum, prepared_attributes["sand_type"])

    return prepared_attributes

def ingest_from_json(filepath: str, ModelClass: type, pipeline: IngestionPipeline):
    """Reads a category JSON file and ingests all entries."""
    if not os.path.exists(filepath):
        print(f"File not found: {filepath}")
        return

    with open(filepath, 'r', encoding='utf-8') as f:
        data = json.load(f)

    for key, attributes in data.items():
        print(f"\nProcessing: {key}")
        
        # 1. Extract raw text and image dictionaries
        raw_texts = attributes.pop("text_descriptions", [])
        image_data = attributes.pop("images", [])

        # 2. Process Text using the Embeddings Class Chunker
        full_text = " ".join(raw_texts)
        
        # Use the built-in LangChain chunker from the embeddings class
        chunked_descriptions = pipeline.embeddings.chunk_text(full_text) if full_text.strip() else []

        # 3. Verify image paths and extract captions
        valid_images = []
        valid_captions = []
        
        for img_obj in image_data:
            img_path = img_obj.get("path")
            img_caption = img_obj.get("caption", "")
            
            if img_path and os.path.exists(img_path):
                valid_images.append(img_path)
                valid_captions.append(img_caption)
            else:
                print(f"  Warning: Image '{img_path}' for {key} was not found on disk.")

        # 4. Dynamically create the SQLAlchemy Object
        entity = ModelClass(**_prepare_entity_attributes(ModelClass, attributes))

        # 5. Push to databases
        print(f"  Ingesting {entity.name} with {len(chunked_descriptions)} optimized text chunks and {len(valid_images)} images.")
        pipeline.ingest_entity(
            entity=entity,
            text_descriptions=chunked_descriptions,
            image_paths=valid_images,
            image_captions=valid_captions,
        )

if __name__ == "__main__":
    print("Starting the Automated Ingestion Pipeline...")
    pipeline = IngestionPipeline()

    base_storage_dir = "data/storage"

    # Iterate through all configured categories
    for category_name, ModelClass in CATEGORY_MODELS.items():
        print(f"\n--- Starting category: {category_name.upper()} ---")
        
        json_path = os.path.join(base_storage_dir, category_name, f"{category_name}.json")
        
        try:
            ingest_from_json(json_path, ModelClass, pipeline)
        except Exception as e:
            print(f"Failed to process category '{category_name}': {e}")

    print("\nIngestion Completed.")