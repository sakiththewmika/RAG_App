from typing import Dict, List, Tuple
from src.retrieval.retriever import MultimodalRetriever
from src.models.retrieval import RetrievedContext, ScoredChunk, ScoredImage
from src.llm.PromptBuilder import PromptBuilder
from src.llm.langchain_llm import LangChainLLMService
import uuid


if __name__ == "__main__":
    # Initialize Pipeline
    pipeline = MultimodalRetriever()
    prompt_builder = PromptBuilder()
    llm_service = LangChainLLMService()

    print("Pipeline initialized. Performing sample retrieval...")

    # Sample text query
    text_query = "What are the scenic waterfalls in Sri Lanka?"
    text_results : List[RetrievedContext] = pipeline.search(query_text=text_query, top_k=1)

    prompt_messages = llm_service.build_prompt_messages(user_query=text_query, retrieved_data=text_results)
    session_id = str(uuid.uuid4())
    response = llm_service.invoke(user_query=text_query, retrieved_data=text_results,session_id=session_id) #added session_id

    print(f"LLM Response for text query '{text_query}':\n{response}\n")

