import os
import sys  # Added to handle command line arguments
from typing import Dict, List, Tuple
from src.retrieval.retriever import MultimodalRetriever
from src.models.retrieval import RetrievedContext, ScoredChunk, ScoredImage
from src.llm.PromptBuilder import PromptBuilder
from src.llm.langchain_llm import LangChainLLMService
from src.utills.parser import LLMPaser

if __name__ == "__main__":
    # Validate that the user provided an argument
    if len(sys.argv) < 2:
        print("Error: Missing user query.")
        print('Usage: python script_name.py "Your search query here"')
        sys.exit(1)

    # Get the user query from the first command line argument
    user_query = sys.argv[1]

    print("Starting Knowledge Base Retrieval & Generation Pipeline Test...\n")
    print(f"User Query: {user_query}\n")
    
    # Initialize components
    retriever = MultimodalRetriever()
    prompt_builder = PromptBuilder()
    llm_service = LangChainLLMService()
    router = LLMPaser()

    # 2. Let the LLM extract the parameters
    extracted_params = router.extract_search_parameters(user_query)

    # 3. Build the exact dictionary of arguments
    search_args = extracted_params.to_search_kwargs()

    results = retriever.search(
        **search_args,
        query_image_path=None, 
        top_k=3
    )

    response = llm_service.invoke(user_query, results, session_id="test_session_001")

    print(response)
