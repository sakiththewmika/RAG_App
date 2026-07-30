from src.llm.langchain_llm import LangChainLLMService
from prompt_builder_example import waterfall_1, waterfall_2


if __name__ == "__main__":
    llm_service = LangChainLLMService()
    response = llm_service.invoke(
        user_query="Who is the president of Sri Lanka?",
        retrieved_data=[waterfall_1, waterfall_2],
    )
    print(response)
