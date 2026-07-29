import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.append(str(REPO_ROOT))

from langchain_core.runnables import RunnableLambda
from langchain_core.output_parsers import StrOutputParser

# 1. IMPORT CHATGROQ INSTEAD OF CHATOPENAI
from langchain_groq import ChatGroq 

from src.llm.PromptBuilder import PromptBuilder
from src.models.retrieval import ScoredChunk, ScoredImage, RetrievedContext
from prompt_builder_example import waterfall_1, waterfall_2

import os
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

# Instantiate your custom PromptBuilder
prompt_builder = PromptBuilder()

# Wrap the build_prompt method in a RunnableLambda
prompt_runnable = RunnableLambda(
    lambda inputs: prompt_builder.build_prompt(
        user_query=inputs["user_query"],
        retrieved_data=inputs["retrieved_data"]
    )
)

# 2. INSTANTIATE CHATGROQ WITH THE VISION MODEL
# We use Qwen 3.6 27B as it is Groq's supported multimodal model
llm = ChatGroq(
    model="qwen/qwen3.6-27b", 
    temperature=0.2,
)

# Construct the LCEL Chain using the pipe (|) operator
rag_chain = prompt_runnable | llm | StrOutputParser()

# Execute/Invoke the Chain
if __name__ == "__main__":
    
    response = rag_chain.invoke({
        "user_query": "Show me scenic waterfalls in Sri Lanka.",
        "retrieved_data": [waterfall_1, waterfall_2]
    })

    print(response)