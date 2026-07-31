import base64
import streamlit as st

def get_base64_encoded_image(image_path: str) -> str:
    """Reads an image and returns its base64 representation."""
    with open(image_path, "rb") as img_file:
        return base64.b64encode(img_file.read()).decode()

def inject_custom_css(bg_image_path: str):
    """Injects all glassmorphism CSS and background overrides."""
    bg_img_base64 = get_base64_encoded_image(bg_image_path)
    
    st.markdown(
        f"""
        <style>
        /* 1. Background Image */
        [data-testid="stAppViewContainer"] {{
            background-image: url("data:image/jpeg;base64,{bg_img_base64}");
            background-size: cover;
            background-position: center;
            background-repeat: no-repeat;
            background-attachment: fixed !important;
        }}
        .stApp {{ background-color: transparent !important; }}
        
        /* 2. Header & Main Area */
        header[data-testid="stHeader"] {{ background-color: transparent !important; }}
        .stMain {{
            background-color: rgba(17, 24, 39, 0.2) !important; 
            backdrop-filter: blur(5px) !important;
            -webkit-backdrop-filter: blur(5px) !important;
        }}
        .block-container {{
            background-color: transparent !important;
            box-shadow: none !important;
            border: none !important;
        }}

        /* 3. Sidebar Glassmorphism & Spacing */
        [data-testid="stSidebar"] {{
            background-color: rgba(17, 24, 39, 0.6) !important;
            backdrop-filter: blur(15px) !important;
            -webkit-backdrop-filter: blur(15px) !important;
            border-right: 1px solid rgba(255, 255, 255, 0.1) !important;
        }}
        [data-testid="stSidebarHeader"] {{
            padding: 0 !important;
            height: 0 !important;
            min-height: 0 !important;
            display: none !important;
        }}
        [data-testid="stSidebarUserContent"] {{ padding-top: 2rem !important; }}

        /* 4. Chat Input Fixes */
        div[data-testid="stBottom"], div[data-testid="stBottom"] > div {{
            background-color: transparent !important; 
            border: none !important;
            box-shadow: none !important;
        }}
        div[data-testid="stChatInput"] {{ background-color: transparent !important; }}
        div[data-testid="stChatInput"] > div {{
            background-color: rgba(30, 30, 30, 0.6) !important;
            backdrop-filter: blur(15px) !important;
            border: 1px solid rgba(255, 255, 255, 0.2) !important;
            border-radius: 20px !important;
        }}
        div[data-testid="stChatInput"] textarea {{ color: white !important; }}

        /* 5. Chat Bubbles */
        .stChatMessage {{
            background-color: rgba(30, 30, 30, 0.5) !important;
            backdrop-filter: blur(10px) !important;
            border-radius: 15px !important;
            padding: 20px !important;
            margin-bottom: 15px !important;
            border: 1px solid rgba(255, 255, 255, 0.1) !important;
        }}

        /* 6. Radio Button Styling */
        div[role="radiogroup"] > label {{ padding-bottom: 12px; }}
        div[role="radiogroup"] p {{ font-size: 14px !important; }}
        </style>
        """,
        unsafe_allow_html=True
    )

def render_sidebar_header():
    """Renders the top logo and line for the sidebar."""
    st.markdown(
        """
        <div style="margin-top: -10px; margin-bottom: 25px;">
            <h1 style="margin: 0; padding-bottom: 15px; font-weight: 700;">Serendipity AI</h1>
            <hr style="margin: 0; border: none; border-top: 1px solid rgba(255, 255, 255, 0.2);">
        </div>
        """,
        unsafe_allow_html=True
    )

def render_sidebar_footer():
    """Renders the line and subheader below the new chat button."""
    st.markdown(
        """
        <div style="margin-top: 10px; margin-bottom: 15px;">
            <hr style="margin: 0; border: none; border-top: 1px solid rgba(255, 255, 255, 0.2); margin-bottom: 15px;">
            <h3 style="margin: 0; font-size: 1.1rem; font-weight: 600; color: #FFFFFF;">Recent Conversations</h3>
        </div>
        """,
        unsafe_allow_html=True
    )

def render_welcome_screen():
    """Renders the disappearing welcome text in the main chat area."""
    st.markdown(
        """
        <div style="display: flex; flex-direction: column; align-items: center; justify-content: center; height: 65vh; text-align: center;">
            <h1 style="font-size: 4.5rem; font-weight: 700; margin-bottom: 10px; text-shadow: 2px 2px 8px rgba(0,0,0,0.6);">
                Serendipity AI
            </h1>
            <p style="font-size: 1.2rem; color: #e5e7eb; max-width: 600px; text-shadow: 1px 1px 4px rgba(0,0,0,0.6);">
                Your multimodal guide to discovering the waterfalls, mountains, and hidden heritage of Sri Lanka.
            </p>
        </div>
        """,
        unsafe_allow_html=True
    )