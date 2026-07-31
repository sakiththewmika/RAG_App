import os
import re
import tempfile
import streamlit as st
from typing import List

# Import your custom modules
from src.retrieval.retriever import MultimodalRetriever
from src.models.retrieval import RetrievedContext
from src.llm.langchain_llm import LangChainLLMService

# --- Page Configuration ---
st.set_page_config(
    page_title="Multimodal RAG Application",
    layout="wide"
)

# --- Custom CSS for UI Polish ---
# Adds vertical spacing between chat session names in the sidebar
# --- Custom CSS for UI Polish & Glassmorphism ---
st.markdown(
    """
    <style>
    /* 1. Full Screen Background Image */
    .stApp {
        background-image: url("https://images.unsplash.com/photo-1589553416260-f586c8f1514f?q=80&w=2940&auto=format&fit=crop"); 
        background-size: cover;
        background-position: center;
        background-attachment: fixed;
    }

    /* 2. Make the header transparent */
    header[data-testid="stHeader"] {
        background-color: transparent !important;
    }

    /* 3. Glassmorphism for the Sidebar */
    [data-testid="stSidebar"] {
        background-color: rgba(17, 24, 39, 0.6) !important;
        backdrop-filter: blur(15px) !important;
        -webkit-backdrop-filter: blur(15px) !important;
        border-right: 1px solid rgba(255, 255, 255, 0.1) !important;
    }

    /* 4. Full Main Area Blur (Replaces the awkward block-container box) */
    /* This applies a uniform, subtle blur to the entire right side of the app */
    .stMain {
        background-color: rgba(17, 24, 39, 0.2) !important; 
        backdrop-filter: blur(5px) !important;
        -webkit-backdrop-filter: blur(5px) !important;
    }
    
    /* Strip the old block-container styling to remove the weird floating box */
    .block-container {
        background-color: transparent !important;
        box-shadow: none !important;
        backdrop-filter: none !important;
        -webkit-backdrop-filter: none !important;
        border: none !important;
    }

    /* 5. Fix the Bottom Chat Container (Targeting the nested div) */
    div[data-testid="stBottom"] {
        background-color: transparent !important; 
    }
    div[data-testid="stBottom"] > div {
        background-color: rgba(17, 24, 39, 0.5) !important;
        backdrop-filter: blur(15px) !important;
        -webkit-backdrop-filter: blur(15px) !important;
        border-top: 1px solid rgba(255, 255, 255, 0.1) !important;
    }

    /* 6. Fix the Chat Input Box (Targeting the nested div) */
    div[data-testid="stChatInput"] {
        background-color: transparent !important;
    }
    div[data-testid="stChatInput"] > div {
        background-color: rgba(30, 30, 30, 0.6) !important;
        backdrop-filter: blur(15px) !important;
        -webkit-backdrop-filter: blur(15px) !important;
        border: 1px solid rgba(255, 255, 255, 0.2) !important;
        border-radius: 20px !important;
    }
    /* Ensure the text typing area itself is transparent */
    div[data-testid="stChatInput"] textarea {
        background-color: transparent !important;
        color: white !important;
    }

    /* 7. Glassmorphism for Individual Chat Bubbles */
    .stChatMessage {
        background-color: rgba(30, 30, 30, 0.5) !important;
        backdrop-filter: blur(10px) !important;
        -webkit-backdrop-filter: blur(10px) !important;
        border-radius: 15px !important;
        padding: 20px !important;
        margin-bottom: 15px !important;
        border: 1px solid rgba(255, 255, 255, 0.1) !important;
    }

    /* 8. Existing Radio Button Spacing & Font Size */
    div[role="radiogroup"] > label {
        padding-bottom: 12px;
    }
    div[role="radiogroup"] p {
        font-size: 14px !important;
    }
    </style>
    """,
    unsafe_allow_html=True
)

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
if "chats" not in st.session_state:
    st.session_state.chats = {"New Chat": []}

if "current_chat" not in st.session_state:
    st.session_state.current_chat = "New Chat"

# --- Sidebar: Clean Conversation Management ---
with st.sidebar:
    st.title("🗂️ Conversations")
    
    if st.button("➕ New Chat", use_container_width=True):
        new_chat_name = f"New Chat {len(st.session_state.chats) + 1}"
        st.session_state.chats[new_chat_name] = []
        st.session_state.current_chat = new_chat_name
        st.rerun()
        
    st.markdown("---")
    
    # Reverse the list so the most recently updated chat is at the top
    chat_names = list(reversed(list(st.session_state.chats.keys())))
    
    selected_chat = st.radio(
        "Active Sessions", 
        chat_names, 
        index=chat_names.index(st.session_state.current_chat),
        label_visibility="collapsed"
    )
    
    if selected_chat != st.session_state.current_chat:
        st.session_state.current_chat = selected_chat
        st.rerun()

# --- Main Interface ---
st.title("📚 Multimodal RAG Application")

# Fetch messages for the currently selected chat
current_messages = st.session_state.chats[st.session_state.current_chat]

# 1. Render existing chat history
for message in current_messages:
    with st.chat_message(message["role"]):
        if message.get("thinking"):
            with st.expander("💭 Thinking Process", expanded=False):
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

# 2. Native Multimodal Chat Interaction
prompt = st.chat_input(
    "Ask a question, search for places, or describe an attached image...", 
    accept_file=True, 
    file_type=["jpg", "jpeg", "png"]
)

if prompt:
    user_query = prompt.text
    temp_image_path = None

    if prompt.files:
        uploaded_file = prompt.files[0]
        temp_dir = tempfile.mkdtemp()
        temp_image_path = os.path.join(temp_dir, uploaded_file.name)
        with open(temp_image_path, "wb") as f:
            f.write(uploaded_file.getbuffer())

    # --- DYNAMIC RENAMING LOGIC ---
    # Check if this is the very first message in the current session
    is_first_message = len(current_messages) == 0
    
    if is_first_message and user_query:
        # Create a title based on the first 25 characters of the prompt
        new_title = user_query[:25].strip() + "..." if len(user_query) > 25 else user_query.strip()
        
        # Ensure the new title is strictly unique (prevents dict key collisions)
        base_title = new_title
        counter = 1
        while new_title in st.session_state.chats and new_title != st.session_state.current_chat:
            new_title = f"{base_title} ({counter})"
            counter += 1
            
        # Replace the old generic key with the new title
        old_chat_name = st.session_state.current_chat
        st.session_state.chats[new_title] = st.session_state.chats.pop(old_chat_name)
        st.session_state.current_chat = new_title
        
        # Re-point current_messages to the newly named dictionary key
        current_messages = st.session_state.chats[st.session_state.current_chat]

    # --- REORDERING LOGIC ---
    # Pop and re-insert the active chat. This moves it to the end of the dictionary, 
    # meaning it will appear at the top of our reversed list in the sidebar.
    active_chat_data = st.session_state.chats.pop(st.session_state.current_chat)
    st.session_state.chats[st.session_state.current_chat] = active_chat_data

    # Record user message
    user_msg_data = {
        "role": "user", 
        "content": user_query if user_query else "Attached an image for analysis.",
        "query_image": temp_image_path
    }
    current_messages.append(user_msg_data)
    
    with st.chat_message("user"):
        if user_query:
            st.markdown(user_query)
        if temp_image_path and os.path.exists(temp_image_path):
            st.image(temp_image_path, caption="Attached Image", width=300)

    # Assistant reasoning & generation
    with st.chat_message("assistant"):
        with st.spinner("Searching database and generating response..."):
            try:
                # Step A: Perform Retrieval
                text_results: List[RetrievedContext] = pipeline.search(
                    query_text=user_query if user_query else None, 
                    query_image_path=temp_image_path,
                    top_k=2
                )

                total_allowed_retrieved_images = 2 if temp_image_path else 3
                current_image_count = 0

                for context in text_results:
                    if hasattr(context, 'image_paths') and context.image_paths:
                        remaining_slots = total_allowed_retrieved_images - current_image_count
                        if remaining_slots <= 0:
                            context.image_paths = [] 
                        else:
                            context.image_paths = context.image_paths[:remaining_slots]
                            current_image_count += len(context.image_paths)

                # Step B: Generate LLM Response
                raw_response = llm_service.invoke(
                    user_query=user_query if user_query else "Describe this image/attraction.", 
                    retrieved_data=text_results
                )

                llm_thinking = ""
                think_match = re.search(r'<think>(.*?)(?:</think>|$)', raw_response, re.DOTALL | re.IGNORECASE)
                
                if think_match:
                    llm_thinking = think_match.group(1).strip()
                    raw_response = re.sub(r'<think>.*?(?:</think>|$)', '', raw_response, flags=re.DOTALL | re.IGNORECASE).strip()

                # Step C: Format Context & Retrieval Information
                found_images = []
                for context in text_results:
                    if hasattr(context, 'image_paths') and context.image_paths:
                        for img in context.image_paths:
                            path = getattr(img, 'image_path', str(img))
                            found_images.append(path)

                markdown_img_paths = re.findall(r'!\[.*?\]\((.*?)\)', raw_response)
                for img_path in markdown_img_paths:
                    if img_path not in found_images:
                        found_images.append(img_path)

                clean_response = re.sub(r'!\[.*?\]\((.*?)\)', '', raw_response).strip()

                # --- Render Components ---
                if llm_thinking:
                    with st.expander("💭 Thinking Process", expanded=False):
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

                # Step E: Save assistant response
                current_messages.append({
                    "role": "assistant",
                    "content": clean_response,
                    "thinking": llm_thinking, 
                    "images": valid_images
                })
                
                # Rerun to cleanly update the sidebar title immediately
                st.rerun()
                
            except Exception as e:
                st.error(f"An error occurred: {e}")