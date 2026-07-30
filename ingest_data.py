import os
import json
from src.ingestion.pipeline import IngestionPipeline
from src.models.entities import Attraction, Waterfall

# Map your JSON filenames to the correct SQLAlchemy Class
CATEGORY_MODELS = {
    "waterfalls": Waterfall,
    # "beaches": Beach, 
}

def ingest_from_json(filepath: str, ModelClass: type, pipeline: IngestionPipeline):
    """Reads a category JSON file and ingests all entries."""
    if not os.path.exists(filepath):
        print(f"File not found: {filepath}")
        return

    with open(filepath, 'r', encoding='utf-8') as f:
        data = json.load(f)

    for key, attributes in data.items():
        print(f"\nProcessing: {key}")
        
        # 1. Extract raw text and images
        raw_texts = attributes.pop("text_descriptions", [])
        image_paths = attributes.pop("images", [])

        # 2. Process Text using the Embeddings Class Chunker
        full_text = " ".join(raw_texts)
        
        # Use the built-in LangChain chunker from the embeddings class
        chunked_descriptions = pipeline.embeddings.chunk_text(full_text) if full_text.strip() else []

        # 3. Verify image paths actually exist on disk before sending to Qdrant
        valid_images = [img for img in image_paths if os.path.exists(img)]
        if len(valid_images) < len(image_paths):
            print(f"  Warning: Some images for {key} were not found on disk.")

        # 4. Dynamically create the SQLAlchemy Object (Waterfall, Beach, etc.)
        entity = ModelClass(**attributes)

        # 5. Push to databases
        print(f"  Ingesting {entity.name} with {len(chunked_descriptions)} optimized text chunks and {len(valid_images)} images.")
        pipeline.ingest_entity(
            entity=entity,
            text_descriptions=chunked_descriptions,
            image_paths=valid_images,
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