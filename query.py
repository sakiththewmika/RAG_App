from typing import Dict, List, Tuple
from src.retrieval.retriever import MultimodalRetriever
from src.models.retrieval import RetrievedContext, ScoredChunk, ScoredImage

if __name__ == "__main__":
    print("Starting the Ingestion Pipeline...")
    # Initialize Pipeline
    pipeline = MultimodalRetriever()

    print("Pipeline initialized. Performing sample retrieval...")

    # Sample text query
    text_query = "What is the heighest waterfall in Sri Lanka?"
    text_results : List[RetrievedContext] = pipeline.text_search(query_text=text_query, top_k=1)

    print(f"Text Query Results for '{text_query}':")
    for result in text_results:
        print(f"Attraction ID: {result.attraction_id}, Name: {result.name}, Category: {result.category}, Max Score: {result.max_similarity_score}")
        for chunk in result.text_chunks:
            print(f"  Text Chunk: {chunk.text}, Score: {chunk.score}")


    # Sample image query
    image_query_path = "data/storage/waterfalls/images/Laxapana.jpg"
    image_results : List[RetrievedContext] = pipeline.image_search(query_image_path=image_query_path, top_k=1)

    print(f"\nImage Query Results for '{image_query_path}':")
    for result in image_results:
        print(f"Attraction ID: {result.attraction_id}, Name: {result.name}, Category: {result.category}, Max Score: {result.max_similarity_score}")
        for img in result.image_paths:
            print(f"  Image Path: {img.image_path}, Score: {img.score}")
