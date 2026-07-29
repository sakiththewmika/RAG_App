from src.ingestion.pipeline import IngestionPipeline
from src.models.entities import Waterfall

if __name__ == "__main__":
    print("Starting the Ingestion Pipeline...")
    # Initialize Pipeline
    pipeline = IngestionPipeline()

    print("Pipeline initialized. Ingesting sample waterfall data...")
    # Define Waterfall Object
    laxapana = Waterfall(
        name="Laxapana Falls",
        ticket_price=100.00,
        open_from="06:00:00",
        open_to="18:00:00",
        district="Nuwara Eliya",
        province="Central",
        height=126.00,
        safe_for_swimming=False,
        trekking_difficulty="Easy",
    )

    text_chunks = [
        "Located in Maskeliya, Laxapana Falls is historically significant and vital for hydroelectric power generation.",
        " The Mahaweli River feeds this powerful torrent nestled deep in the western hill country."
    ]

    image_files = ["data/storage/waterfalls/images/Laxapana.jpg"]

    # Ingest Data
    pipeline.ingest_waterfall(
        waterfall=laxapana,
        text_descriptions=text_chunks,
        image_paths=image_files,
    )