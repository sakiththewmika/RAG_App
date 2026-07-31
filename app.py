import os
import re
import streamlit as st
from typing import List

# Import your custom modules
from src.retrieval.retriever import MultimodalRetriever
from src.models.retrieval import RetrievedContext
from src.llm.langchain_llm import LangChainLLMService

# --- Page Configuration ---
st.set_page_config(
    page_title="Multimodal RAG",
    page_icon="📚",
    layout="centered"
)

st.title("📚 Multimodal RAG Application")
st.markdown("Ask questions based on your ingested documents and images.")

# --- Service Initialization ---
@st.cache_resource(show_spinner="Initializing RAG Pipeline...")
def load_rag_pipeline():
    retriever = MultimodalRetriever()
    llm = LangChainLLMService()
    return retriever, llm

try:
    pipeline, llm_service = load_rag_pipeline()
except Exception as e:
    st.error(f"Failed to initialize the RAG pipeline. Error: {e}")
    st.stop()

# --- Session State Management ---
if "messages" not in st.session_state:
    st.session_state.messages = []

# Render existing chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        # Render collapsible thinking section if present
        if message.get("thinking"):
            with st.expander("💭 Thinking Process & Context", expanded=False):
                st.markdown(message["thinking"])
        
        # Render main text response
        st.markdown(message["content"])
        
        # Render images attached to this message
        if message.get("images"):
            for img_path in message["images"]:
                if os.path.exists(img_path):
                    st.image(img_path, caption=os.path.basename(img_path), use_container_width=True)

# --- Chat Interaction ---
if user_query := st.chat_input("What are the scenic waterfalls in Sri Lanka?"):
    
    # 1. Show user message
    st.chat_message("user").markdown(user_query)
    st.session_state.messages.append({"role": "user", "content": user_query})

    # 2. Assistant reasoning & generation
    with st.chat_message("assistant"):
        with st.spinner("Searching documents and generating response..."):
            try:
                # Step A: Perform Retrieval
                text_results: List[RetrievedContext] = pipeline.search(
                    query_text=user_query, 
                    top_k=1
                )

                # Step B: Generate LLM Response
                raw_response = llm_service.invoke(
                    user_query=user_query, 
                    retrieved_data=text_results,
                    session_id="user_123"
                )

                # --- NEW: Extract <think> tags ---
                llm_thinking = ""
                think_match = re.search(r'<think>(.*?)</think>', raw_response, re.DOTALL | re.IGNORECASE)
                if think_match:
                    llm_thinking = think_match.group(1).strip()
                    # Remove the <think> block from the raw response
                    raw_response = re.sub(r'<think>.*?</think>', '', raw_response, flags=re.DOTALL | re.IGNORECASE).strip()


                # Step C: Format Thinking / Retrieval Information for UI
                thinking_text = "### Retrieved Context Details\n"
                found_images = []

                for idx, context in enumerate(text_results, 1):
                    thinking_text += f"\n**Retrieved Block #{idx}:**\n"
                    thinking_text += f"```text\n{str(context)}\n```\n"

                # --- NEW: Add the LLM's internal reasoning to the expander ---
                if llm_thinking:
                    thinking_text += f"\n### Model Reasoning\n{llm_thinking}\n"

                # Extract local image paths from the RetrievedContext objects
                for context in text_results:
                    if hasattr(context, 'scored_images') and context.scored_images:
                        for img in context.scored_images:
                            path = getattr(img, 'path', getattr(img, 'image_path', str(img)))
                            found_images.append(path)

                # Step D: Extract local image paths from Markdown tags like ![alt](path)
                markdown_img_paths = re.findall(r'!\[.*?\]\((.*?)\)', raw_response)
                for img_path in markdown_img_paths:
                    if img_path not in found_images:
                        found_images.append(img_path)

                # Clean markdown syntax tags so raw text doesn't show broken image links
                clean_response = re.sub(r'!\[.*?\]\((.*?)\)', '', raw_response).strip()

                # --- Render Components ---

                # 1. Collapsible Thinking Section
                with st.expander("💭 Thinking Process & Context", expanded=False):
                    st.markdown(thinking_text)

                # 2. Response Text
                st.markdown(clean_response)

                # 3. Local Images Rendered natively via st.image
                valid_images = []
                for path in found_images:
                    clean_path = path.strip()
                    if os.path.exists(clean_path):
                        st.image(
                            clean_path, 
                            caption=os.path.basename(clean_path), 
                            use_container_width=True
                        )
                        valid_images.append(clean_path)

                # Step E: Save to history
                st.session_state.messages.append({
                    "role": "assistant",
                    "content": clean_response,
                    "thinking": thinking_text,
                    "images": valid_images
                })

            except Exception as e:
                st.error(f"An error occurred: {e}")