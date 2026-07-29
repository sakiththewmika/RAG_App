import os
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage
from src.models.route import QueryRoute


class LLMRouter:
    def __init__(self, model_name: str = "llama-3.1-8b-instant"):
        llm = ChatGroq(
            model=model_name,
            temperature=0  # Zero temperature for deterministic routing outputs
        )
        
        # Binds the Pydantic schema for structured output parsing
        self.router_chain = llm.with_structured_output(QueryRoute)
        
    def get_routing_decision(self, user_query: str) -> QueryRoute:
        system_prompt = """
        You are a travel database routing assistant. Your job is to analyze the user's query 
        and break it down into searchable components.
        
        Routing Logic:
        - "structured": Query asks ONLY for factual data (prices, times, locations).
        - "semantic": Query asks for vibes, descriptions, or history (e.g., "romantic", "hidden gem").
        - "hybrid": Query combines hard facts/locations with semantic descriptions.
        - "image": Query explicitly asks for visual similarity (e.g., "looks like").
        
        Extract any hard constraints (like district or category) into the filters object. 
        Put the remaining descriptive keywords into the search_text.
        """
        
        messages = [
            SystemMessage(content=system_prompt),
            HumanMessage(content=user_query)
        ]
        
        # Returns a fully instantiated QueryRoute Pydantic object
        return self.router_chain.invoke(messages)