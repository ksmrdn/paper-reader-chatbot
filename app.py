"""
Paper Reader Chatbot - Main Streamlit Application
A chatbot that helps users understand academic papers through intelligent Q&A
"""

import streamlit as st
import os
from utils.pdf_parser import PaperParser
from utils.gemini_handler import GeminiHandler
from config import EXPLANATION_LEVELS, DEPTH_LEVELS, LANGUAGE_STYLE, FOCUS_AREA
from dotenv import load_dotenv

load_dotenv()

# ============================================================================
# PAGE CONFIGURATION
# ============================================================================

st.set_page_config(
    page_title="📄 Paper Reader Chatbot",
    page_icon="📚",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better UI
st.markdown("""
<style>
    .main {
        padding: 2rem;
    }
    .stTabs [data-baseweb="tab-list"] button [data-testid="stMarkdownContainer"] p {
        font-size: 1.1rem;
    }
    .chat-message {
        padding: 1rem;
        border-radius: 0.5rem;
        margin-bottom: 1rem;
    }
    .user-message {
        background-color: #e3f2fd;
        border-left: 4px solid #2196f3;
    }
    .bot-message {
        background-color: #f5f5f5;
        border-left: 4px solid #4caf50;
    }
</style>
""", unsafe_allow_html=True)

# ============================================================================
# SESSION STATE INITIALIZATION
# ============================================================================

if "paper_loaded" not in st.session_state:
    st.session_state.paper_loaded = False
    st.session_state.paper_content = ""
    st.session_state.paper_info = {}
    st.session_state.explanation_level = "intermediate"
    st.session_state.depth = "detailed_analysis"
    st.session_state.chat_messages = []
    st.session_state.gemini_handler = None

# ============================================================================
# HEADER
# ============================================================================

st.title("📄 Paper Reader Chatbot")
st.markdown("""
An intelligent assistant to help you understand academic papers through interactive Q&A.
Simply upload a PDF paper and ask questions about its content!
""")

st.divider()

# ============================================================================
# SIDEBAR - FILE UPLOAD & SETTINGS
# ============================================================================

with st.sidebar:
    st.header("⚙️ Settings & Upload")
    
    # File upload
    uploaded_file = st.file_uploader(
        "Upload your PDF paper",
        type="pdf",
        help="Upload an academic paper in PDF format"
    )
    
    if uploaded_file is not None:
        # Save uploaded file temporarily
        temp_pdf_path = f"temp_{uploaded_file.name}"
        with open(temp_pdf_path, "wb") as f:
            f.write(uploaded_file.getbuffer())
        
        # Process PDF
        if not st.session_state.paper_loaded:
            with st.spinner("🔄 Processing PDF..."):
                try:
                    # Parse PDF
                    parser = PaperParser(temp_pdf_path)
                    st.session_state.paper_content = parser.extract_text()
                    st.session_state.paper_info = parser.get_paper_info()
                    
                    # Initialize Gemini handler
                    st.session_state.gemini_handler = GeminiHandler()
                    
                    st.session_state.paper_loaded = True
                    st.success("✅ Paper loaded successfully!")
                    st.balloons()
                    
                except Exception as e:
                    st.error(f"❌ Error loading paper: {str(e)}")
    
    if st.session_state.paper_loaded:
        st.info(f"📋 Paper: {st.session_state.paper_info['file_name']}")
    
    st.divider()
    
    # Parameter Settings
    st.subheader("📊 Parameter Configuration")
    
    st.markdown("**Fixed Parameters:**")
    st.markdown(f"- **Language Style:** {LANGUAGE_STYLE}")
    st.markdown(f"- **Focus Area:** {FOCUS_AREA}")
    
    st.markdown("**Interactive Parameters:**")
    
    # Explanation Level Selection with confirmation
    st.markdown("**Explanation Level** (with confirmation)")
    explanation_cols = st.columns(3)
    
    for idx, (level_key, level_info) in enumerate(EXPLANATION_LEVELS.items()):
        with explanation_cols[idx]:
            if st.button(
                f"{level_key.upper()}\n{level_info['description']}",
                key=f"level_{level_key}",
                use_container_width=True,
                help=f"Set to {level_key}"
            ):
                st.session_state.explanation_level = level_key
    
    # Confirmation for explanation level
    st.markdown(f"**Selected Level:** `{st.session_state.explanation_level}`")
    
    st.divider()
    
    # Depth Selection with confirmation
    st.markdown("**Analysis Depth** (with confirmation)")
    depth_cols = st.columns(2)
    
    for idx, (depth_key, depth_info) in enumerate(DEPTH_LEVELS.items()):
        with depth_cols[idx]:
            if st.button(
                f"{depth_key.replace('_', ' ').upper()}\n{depth_info['description']}",
                key=f"depth_{depth_key}",
                use_container_width=True,
                help=f"Set to {depth_key}"
            ):
                st.session_state.depth = depth_key
    
    # Confirmation for depth
    st.markdown(f"**Selected Depth:** `{st.session_state.depth}`")
    
    st.divider()
    
    # Reset button
    if st.button("🔄 Reset Chat", use_container_width=True):
        st.session_state.chat_messages = []
        if st.session_state.gemini_handler:
            st.session_state.gemini_handler.clear_chat_history()
        st.success("Chat history cleared!")

# ============================================================================
# MAIN CONTENT
# ============================================================================

if not st.session_state.paper_loaded:
    st.info("👈 Please upload a PDF paper to get started!")
    st.stop()

# Create tabs for different features
tab1, tab2, tab3 = st.tabs(["💬 Chat", "📝 Summary", "ℹ️ Paper Info"])

# ============================================================================
# TAB 1: CHAT INTERFACE
# ============================================================================

with tab1:
    st.subheader("💬 Ask Questions About Your Paper")
    
    # Display current settings
    settings_col1, settings_col2 = st.columns(2)
    with settings_col1:
        st.markdown(f"**📊 Explanation Level:** {st.session_state.explanation_level}")
    with settings_col2:
        st.markdown(f"**📏 Analysis Depth:** {st.session_state.depth}")
    
    st.divider()
    
    # Display chat history
    if st.session_state.chat_messages:
        st.subheader("Chat History")
        for msg in st.session_state.chat_messages:
            if msg["role"] == "user":
                st.markdown(f"**👤 You:** {msg['content']}")
            else:
                st.markdown(f"**🤖 Chatbot:** {msg['content']}")
            st.divider()
    
    # User input
    st.subheader("Ask a Question")
    user_question = st.text_area(
        "What would you like to know about this paper?",
        placeholder="E.g., What is the main research question? What are the key findings?",
        height=100,
        key="user_input"
    )
    
    col1, col2 = st.columns([3, 1])
    
    with col1:
        ask_button = st.button("🚀 Ask Question", use_container_width=True)
    
    with col2:
        st.caption(f"Level: {st.session_state.explanation_level}\nDepth: {st.session_state.depth}")
    
    if ask_button and user_question.strip():
        with st.spinner("🤔 Analyzing paper and generating response..."):
            try:
                # Get response from Gemini
                response = st.session_state.gemini_handler.ask_question(
                    paper_content=st.session_state.paper_content,
                    question=user_question,
                    explanation_level=st.session_state.explanation_level,
                    depth=st.session_state.depth
                )
                
                # Store in session state
                st.session_state.chat_messages.append({
                    "role": "user",
                    "content": user_question
                })
                st.session_state.chat_messages.append({
                    "role": "assistant",
                    "content": response
                })
                
                # Display response
                st.success("✅ Response generated!")
                st.markdown("---")
                st.markdown(f"**🤖 Chatbot:** \n\n{response}")
                
            except Exception as e:
                st.error(f"❌ Error: {str(e)}")
    elif ask_button and not user_question.strip():
        st.warning("⚠️ Please enter a question!")

# ============================================================================
# TAB 2: PAPER SUMMARY
# ============================================================================

with tab2:
    st.subheader("📝 Paper Summary")
    
    st.markdown(f"**📊 Explanation Level:** {st.session_state.explanation_level}")
    
    if st.button("🔄 Generate Summary", key="summary_button"):
        with st.spinner("📚 Generating paper summary..."):
            try:
                summary = st.session_state.gemini_handler.summarize_paper(
                    paper_content=st.session_state.paper_content,
                    explanation_level=st.session_state.explanation_level
                )
                st.markdown(summary)
                
            except Exception as e:
                st.error(f"❌ Error: {str(e)}")

# ============================================================================
# TAB 3: PAPER INFORMATION
# ============================================================================

with tab3:
    st.subheader("ℹ️ Paper Information")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.markdown("**File Details:**")
        st.write(f"- **Filename:** {st.session_state.paper_info.get('file_name', 'N/A')}")
        
        # Safe access to total_pages
        total_pages = st.session_state.paper_info.get('metadata', {}).get('total_pages', 'N/A')
        st.write(f"- **Total Pages:** {total_pages}")
    
    with col2:
        st.markdown("**Paper Preview (First Page):**")
        preview_text = st.session_state.paper_info.get('preview', 'No preview available')
        st.text_area("", value=preview_text, height=200, disabled=True)

# ============================================================================
# FOOTER
# ============================================================================

st.divider()
st.markdown("""
---
**Paper Reader Chatbot** | Powered by Google Gemini API
*An AI-powered tool to help you understand academic papers better*
""")
