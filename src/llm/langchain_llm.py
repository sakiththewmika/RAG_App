from typing import Any, List
from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda, RunnableWithMessageHistory
from langchain_groq import ChatGroq
from src.llm.PromptBuilder import PromptBuilder
from src.models.retrieval import RetrievedContext
from langchain_core.chat_history import InMemoryChatMessageHistory

load_dotenv()


class LangChainLLMService:
    """Encapsulates prompt construction and LLM invocation for a RAG workflow."""

    def __init__(
        self,
        model_name: str = "qwen/qwen3.6-27b",
        temperature: float = 0.2,
        reasoning_effort: str = "none"
    ) -> None:
        self.prompt_builder = PromptBuilder()

        self.llm = self._create_llm(model_name=model_name, temperature=temperature,reasoning_effort=reasoning_effort)

        self.prompt_runnable = RunnableLambda(
            lambda inputs: self.prompt_builder.build_prompt(
                user_query=inputs["user_query"],
                retrieved_data=inputs["retrieved_data"],
                # Extract the history passed by RunnableWithMessageHistory
                chat_history=inputs.get("chat_history", [])
                
            )
            
        )

        # 3. Create memory store
        self._session_store = {}
        
        def get_session_history(session_id: str):
            if session_id not in self._session_store:
                self._session_store[session_id] = InMemoryChatMessageHistory()
                print(session_id)
            return self._session_store[session_id]

        # 4. Save the wrapped chain as an instance attribute
        self.chain = RunnableWithMessageHistory(
            self.prompt_runnable | self.llm,
            get_session_history,
            input_messages_key="user_query",
            history_messages_key="chat_history",
        )

        
        self.rag_chain = self.prompt_runnable | self.llm | StrOutputParser()

    def _create_llm(self, model_name: str, temperature: float, reasoning_effort: str) -> Any:
        if ChatGroq is None:
            raise ImportError(
                "langchain_groq is required to create a Groq-backed LLM service."
            )
        return ChatGroq(model=model_name, temperature=temperature, reasoning_effort=reasoning_effort)
    # def _create_llm(self, model_name: str, temperature: float, reasoning_effort: str) -> Any:
    #     if ChatGroq is None:
    #         raise ImportError(
    #             "langchain_groq is required to create a Groq-backed LLM service."
    #         )
        
    #     # Pass non-standard arguments via model_kwargs
    #     return ChatGroq(
    #         model=model_name, 
    #         temperature=temperature, 
    #         model_kwargs={"reasoning_effort": reasoning_effort}
    #     )
    def build_prompt_messages(self, user_query: str, retrieved_data: List[RetrievedContext]) -> List[dict[str, Any]]:
        """Build the message payload for the LLM without invoking it."""
        return self.prompt_builder.build_prompt(user_query=user_query, retrieved_data=retrieved_data)

    # def invoke(self, user_query: str, retrieved_data: List[RetrievedContext]) -> str:
    #     """Run the RAG chain for the supplied query and retrieved context."""
    #     return self.chain.invoke(
    #         {
    #             "user_query": user_query,
    #             "retrieved_data": retrieved_data,
    #         }
    #     )
    def invoke(
        self, 
        user_query: str, 
        retrieved_data: List[RetrievedContext], 
        session_id: str # Added session_id parameter
    ) -> str:
        """Run the RAG chain for the supplied query and retrieved context."""
        
        # 1. Create the configuration dictionary required by the memory wrapper
        config = {"configurable": {"session_id": session_id}}
        
        # 2. Pass BOTH the input dictionary and the config to invoke()
        response = self.chain.invoke(
            {
                "user_query": user_query,
                "retrieved_data": retrieved_data,
            },
            config=config # <-- This fixes your error
        )
        
        # 3. Extract and return the raw text string from the AI Message object
        return response.content