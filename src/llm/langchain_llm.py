import sys
from pathlib import Path
from typing import Any, List, Optional

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))

from dotenv import load_dotenv
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableLambda

from src.llm.PromptBuilder import PromptBuilder
from src.models.retrieval import RetrievedContext

load_dotenv()

try:
    from langchain_groq import ChatGroq
except ImportError:  # pragma: no cover - handled gracefully at runtime
    ChatGroq = None


class LangChainLLMService:
    """Encapsulates prompt construction and LLM invocation for a RAG workflow."""

    def __init__(
        self,
        model_name: str = "qwen/qwen3.6-27b",
        temperature: float = 0.2,
        prompt_builder: Optional[PromptBuilder] = None,
        llm: Any = None,
    ) -> None:
        self.prompt_builder = prompt_builder or PromptBuilder()
        self.llm = llm or self._create_llm(model_name=model_name, temperature=temperature)
        self.prompt_runnable = RunnableLambda(
            lambda inputs: self.prompt_builder.build_prompt(
                user_query=inputs["user_query"],
                retrieved_data=inputs["retrieved_data"],
            )
        )
        self.rag_chain = self.prompt_runnable | self.llm | StrOutputParser()

    def _create_llm(self, model_name: str, temperature: float) -> Any:
        if ChatGroq is None:
            raise ImportError(
                "langchain_groq is required to create a Groq-backed LLM service."
            )
        return ChatGroq(model=model_name, temperature=temperature)

    def build_prompt_messages(self, user_query: str, retrieved_data: List[RetrievedContext]) -> List[dict[str, Any]]:
        """Build the message payload for the LLM without invoking it."""
        return self.prompt_builder.build_prompt(user_query=user_query, retrieved_data=retrieved_data)

    def invoke(self, user_query: str, retrieved_data: List[RetrievedContext]) -> str:
        """Run the RAG chain for the supplied query and retrieved context."""
        return self.rag_chain.invoke(
            {
                "user_query": user_query,
                "retrieved_data": retrieved_data,
            }
        )

    def __call__(self, user_query: str, retrieved_data: List[RetrievedContext]) -> str:
        return self.invoke(user_query=user_query, retrieved_data=retrieved_data)


__all__ = ["LangChainLLMService"]