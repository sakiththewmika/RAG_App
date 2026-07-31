import streamlit as st
import uuid

def init_session_state():
    """Initializes dictionaries for tracking chats."""
    if "chats" not in st.session_state:
        st.session_state.chats = {"New Chat": []}
    if "current_chat" not in st.session_state:
        st.session_state.current_chat = "New Chat"

    # Initialize a dictionary to map chat names to unique session IDs
    if "session_ids" not in st.session_state:
        st.session_state.session_ids = {"New Chat": str(uuid.uuid4())}

def create_new_chat():
    """Generates a new empty chat session and switches to it."""
    new_chat_name = f"New Chat {len(st.session_state.chats) + 1}"
    st.session_state.chats[new_chat_name] = []

    # Generate a unique UUID for this new chat session
    st.session_state.session_ids[new_chat_name] = str(uuid.uuid4())

    st.session_state.current_chat = new_chat_name
    st.rerun()

def get_current_messages():
    """Returns the message list for the currently active chat."""
    return st.session_state.chats[st.session_state.current_chat]

def get_current_session_id():
    """Returns the unique session ID for the currently active chat."""
    return st.session_state.session_ids[st.session_state.current_chat]

def rename_chat_if_first_message(user_query: str):
    """Dynamically renames the chat based on the user's first prompt."""
    current_messages = get_current_messages()
    is_first_message = len(current_messages) == 0
    
    if is_first_message and user_query:
        new_title = user_query[:25].strip() + "..." if len(user_query) > 25 else user_query.strip()
        
        # Ensure unique title
        base_title = new_title
        counter = 1
        while new_title in st.session_state.chats and new_title != st.session_state.current_chat:
            new_title = f"{base_title} ({counter})"
            counter += 1
            
        old_chat_name = st.session_state.current_chat
        st.session_state.chats[new_title] = st.session_state.chats.pop(old_chat_name)

        #Transfer the session ID to the new name mapping
        st.session_state.session_ids[new_title] = st.session_state.session_ids.pop(old_chat_name)

        st.session_state.current_chat = new_title

def bump_chat_to_top():
    """Pops and re-inserts the active chat so it appears at the top of the sidebar."""
    active_chat_data = st.session_state.chats.pop(st.session_state.current_chat)
    st.session_state.chats[st.session_state.current_chat] = active_chat_data