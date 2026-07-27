import math
from shutil import copyfile
from typing import List
from src.embeddings.multimodal import MultimodalEmbeddings
from dotenv import load_dotenv

load_dotenv()

def ingest_file_pipeline(incoming_file_path: str, modality: str) -> List[float]:    
    embedder = MultimodalEmbeddings()
    if modality == "text":
        # Read file string block to generate vector
        with open(incoming_file_path, "r", encoding="utf-8") as f:
            text_content = f.read()
        vector = embedder.embed_text(text_content)

        print(f"Embedding vector for text file: {vector}")
    elif modality == "image":
        vector = embedder.embed_image(incoming_file_path)

        print(f"Embedding vector for image file: {vector}")
    else:
        raise ValueError("Invalid modality target type specified.")
        

    print(f"Successfully processed")
    return vector


if __name__ == "__main__":
    # Example usage
    incoming_file_path = "storage/sample.txt"  # Replace with your file path
    modality = "text"  # or "image"
    vector = ingest_file_pipeline(incoming_file_path, modality)

    # 1. Check length
    print(f"Dimensions: {len(vector)}") # Should be 512

    # 2. Check magnitude (Euclidean norm)
    magnitude = math.sqrt(sum(x**2 for x in vector))
    print(f"Magnitude: {magnitude}") # Should be ~1.0