from typing import Dict, List, Tuple
from src.retrieval.retriever import MultimodalRetriever
from src.models.retrieval import RetrievedContext, ScoredChunk, ScoredImage
from src.llm.PromptBuilder import PromptBuilder
from src.llm.langchain_llm import LangChainLLMService

if __name__ == "__main__":
    print("Starting the Ingestion Pipeline...")
    # Initialize Pipeline
    pipeline = MultimodalRetriever()
    prompt_builder = PromptBuilder()
    llm_service = LangChainLLMService()

    print("Pipeline initialized. Performing sample retrieval...")

    # Sample text query
    text_query = "What are the scenic waterfalls in Sri Lanka?"
    text_results : List[RetrievedContext] = pipeline.search(query_text=text_query, top_k=3)

    prompt_messages = llm_service.build_prompt_messages(user_query=text_query, retrieved_data=text_results)
    response = llm_service.invoke(user_query=text_query, retrieved_data=text_results)

    print(f"LLM Response for text query '{text_query}':\n{response}\n")

