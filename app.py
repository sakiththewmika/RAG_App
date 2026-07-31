import os
import re
import tempfile
import streamlit as st
from typing import List

# Import our new refactored utilities
from utils.ui_components import inject_custom_css, render_sidebar_header, render_sidebar_footer, render_welcome_screen
from utils.chat_manager import init_session_state, create_new_chat, get_current_messages, rename_chat_if_first_message, bump_chat_to_top, get_current_session_id

# Backend Imports
from src.retrieval.retriever import MultimodalRetriever
from src.models.retrieval import RetrievedContext
from src.llm.langchain_llm import LangChainLLMService
from src.utills.parser import LLMPaser

# --- Page Configuration & Setup ---
st.set_page_config(page_title="Serendipity AI", layout="wide")
inject_custom_css("background.png")
init_session_state()

# --- Service Initialization ---
@st.cache_resource(show_spinner="Initializing RAG Pipeline...")
def load_rag_pipeline():
    return MultimodalRetriever(), LangChainLLMService(), LLMPaser()

try:
    pipeline, llm_service, parser = load_rag_pipeline()
except Exception as e:
    st.error(f"Failed to initialize the RAG pipeline. Error: {e}")
    st.stop()

# --- Sidebar ---
with st.sidebar:
    render_sidebar_header()
    
    if st.button("➕ New Chat", use_container_width=True):
        create_new_chat()
        
    render_sidebar_footer()
    
    chat_names = list(reversed(list(st.session_state.chats.keys())))
    selected_chat = st.radio("Active Sessions", chat_names, index=chat_names.index(st.session_state.current_chat), label_visibility="collapsed")
    
    if selected_chat != st.session_state.current_chat:
        st.session_state.current_chat = selected_chat
        st.rerun()

# --- Main Interface ---
current_messages = get_current_messages()

if len(current_messages) == 0:
    render_welcome_screen()

# 1. Render History
for message in current_messages:
    with st.chat_message(message["role"]):
        if message.get("thinking"):
            with st.expander("Thinking Process", expanded=False):
                st.markdown(message["thinking"])
        
        st.markdown(message["content"])
        
        if message.get("query_image") and os.path.exists(message["query_image"]):
            st.image(message["query_image"], caption="Attached Image", width=300)
        
        if message.get("images"):
            cols = st.columns(min(len(message["images"]), 3))
            for idx, img_path in enumerate(message["images"]):
                if os.path.exists(img_path):
                    with cols[idx % 3]:
                        st.image(img_path, caption=os.path.basename(img_path), width=350)

# 2. Chat Interaction
prompt = st.chat_input("Ask a question, search for places, or describe an attached image...", accept_file=True, file_type=["jpg", "jpeg", "png"])

if prompt:
    user_query = prompt.text
    temp_image_path = None

    if prompt.files:
        uploaded_file = prompt.files[0]
        temp_dir = tempfile.mkdtemp()
        temp_image_path = os.path.join(temp_dir, uploaded_file.name)
        with open(temp_image_path, "wb") as f:
            f.write(uploaded_file.getbuffer())

    # Handle chat logic updates before recording message
    rename_chat_if_first_message(user_query)
    bump_chat_to_top()
    
    # Re-fetch the message list in case the chat was just renamed
    current_messages = get_current_messages()

    # Record User Message
    current_messages.append({
        "role": "user", 
        "content": user_query if user_query else "Attached an image for analysis.",
        "query_image": temp_image_path
    })
    
    with st.chat_message("user"):
        if user_query: st.markdown(user_query)
        if temp_image_path and os.path.exists(temp_image_path):
            st.image(temp_image_path, caption="Attached Image", width=300)

    # 3. Assistant Generation Pipeline
    with st.chat_message("assistant"):
        with st.spinner("Searching database and generating response..."):
            try:
                # Let the LLM extract the parameters
                extracted_params = parser.extract_search_parameters(user_query)
            
                # Build the exact dictionary of arguments
                search_args = extracted_params.to_search_kwargs()

                # Retrieval
                text_results: List[RetrievedContext] = pipeline.search(
                    **search_args,
                    query_image_path=temp_image_path, 
                    top_k=2
                )

                # Fetch the dynamic session ID for the current chat
                active_session_id = get_current_session_id()

                # Enforce Image Limits
                total_allowed = 2 if temp_image_path else 3
                current_img_count = 0
                for context in text_results:
                    if hasattr(context, 'image_paths') and context.image_paths:
                        remaining = total_allowed - current_img_count
                        if remaining <= 0:
                            context.image_paths = [] 
                        else:
                            context.image_paths = context.image_paths[:remaining]
                            current_img_count += len(context.image_paths)

                # LLM Generation
                raw_response = llm_service.invoke(
                    user_query=user_query if user_query else "Describe this image/attraction.", 
                    retrieved_data=text_results,
                    session_id=active_session_id
                )

                # Parse Thinking
                llm_thinking = ""
                think_match = re.search(r'<think>(.*?)(?:</think>|$)', raw_response, re.DOTALL | re.IGNORECASE)
                if think_match:
                    llm_thinking = think_match.group(1).strip()
                    raw_response = re.sub(r'<think>.*?(?:</think>|$)', '', raw_response, flags=re.DOTALL | re.IGNORECASE).strip()

                # Extract and format images
                found_images = []
                for context in text_results:
                    if hasattr(context, 'image_paths') and context.image_paths:
                        for img in context.image_paths:
                            found_images.append(getattr(img, 'image_path', str(img)))

                for img_path in re.findall(r'!\[.*?\]\((.*?)\)', raw_response):
                    if img_path not in found_images:
                        found_images.append(img_path)

                clean_response = re.sub(r'!\[.*?\]\((.*?)\)', '', raw_response).strip()

                # Render output
                if llm_thinking:
                    with st.expander("Thinking Process", expanded=False):
                        st.markdown(llm_thinking)

                st.markdown(clean_response)

                valid_images = []
                if found_images:
                    cols = st.columns(min(len(found_images), 3))
                    for idx, path in enumerate(found_images):
                        clean_path = path.strip()
                        if os.path.exists(clean_path):
                            with cols[idx % 3]:
                                st.image(clean_path, caption=os.path.basename(clean_path), width=350)
                            valid_images.append(clean_path)

                # Save assistant response
                current_messages.append({
                    "role": "assistant", "content": clean_response,
                    "thinking": llm_thinking, "images": valid_images
                })
                
                st.rerun()
                
            except Exception as e:
                st.error(f"An error occurred: {e}")