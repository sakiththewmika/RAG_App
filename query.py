import os
from typing import Dict, List, Tuple
from src.retrieval.retriever import MultimodalRetriever
from src.models.retrieval import RetrievedContext, ScoredChunk, ScoredImage
from src.llm.PromptBuilder import PromptBuilder
from src.llm.langchain_llm import LangChainLLMService
from src.utills.parser import LLMPaser


def print_results(title: str, results: List[RetrievedContext]):
    """Helper function to print formatted database results."""
    print(f"\n==================================================")
    print(f" {title} ")
    print(f"==================================================")
    
    if not results:
        print("No matching records found in database.")
        return

    for idx, ctx in enumerate(results, 1):
        print(f"\n[{idx}] Attraction: {ctx.name} (ID: {ctx.attraction_id})")
        print(f"    Category: {ctx.category} | District: {ctx.district}")
        print(f"    Max Similarity Score: {ctx.max_similarity_score:.4f}")
        
        # 1. Structured SQL Metadata
        if ctx.structured_details:
            print("    --- Relational DB Metadata (PostgreSQL) ---")
            for key, value in ctx.structured_details.items():
                if value is not None and key not in {"id"}:
                    print(f"      * {key.replace('_', ' ').title()}: {value}")
                
        # 2. Text Chunks from Qdrant
        if ctx.text_chunks:
            print("    --- Text Vector DB Chunks (Qdrant) ---")
            for chunk in ctx.text_chunks:
                # Truncate text preview for clean console output
                preview = " ".join(chunk.text.split())[:120]
                print(f"      * [Score: {chunk.score:.4f}] {preview}...")

        # 3. Image Paths from Qdrant
        if ctx.image_paths:
            print("    --- Image Vector DB Hits (Qdrant) ---")
            for img in ctx.image_paths:
                print(f"      * [Score: {img.score:.4f}] {img.image_path}")




if __name__ == "__main__":
    print("Starting Knowledge Base Retrieval & Generation Pipeline Test...\n")
    
    # Initialize components
    retriever = MultimodalRetriever()
    prompt_builder = PromptBuilder()
    llm_service = LangChainLLMService()
    router = LLMPaser()

    user_query = "Show me waterfalls in Nuwara Eliya under 500 rupees that look misty and romantic"

    # 2. Let the LLM extract the parameters
    extracted_params = router.extract_search_parameters(user_query)

    # 3. Build the exact dictionary of arguments
    search_args = extracted_params.to_search_kwargs()

    print(search_args)

    results = retriever.search(
        **search_args,
        query_image_path=None, 
        top_k=3
    )

    print_results("test", results)

    response = llm_service.invoke(user_query, results, session_id="test_session_001")

    print(response)