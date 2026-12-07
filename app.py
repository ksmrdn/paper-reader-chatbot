"""
Paper Reader Chatbot - Main Streamlit Application
A chatbot that helps users understand academic papers through intelligent Q&A
"""

import os
import tempfile

import streamlit as st
from utils.gemini_handler import GeminiHandler
from utils.rag import build_index_from_pages, extract_pages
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

def reset_paper_state():
    """Clear everything tied to a specific PDF (called when a new PDF is uploaded)."""
    st.session_state.paper_loaded = False
    st.session_state.file_key = None
    st.session_state.pages = []
    st.session_state.index = None
    st.session_state.paper_info = {}
    st.session_state.chat_messages = []
    if st.session_state.get("gemini_handler"):
        st.session_state.gemini_handler.clear_chat_history()


if "paper_loaded" not in st.session_state:
    st.session_state.gemini_handler = None
    st.session_state.explanation_level = "intermediate"
    st.session_state.depth = "detailed_analysis"
    reset_paper_state()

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
        file_key = f"{uploaded_file.name}:{uploaded_file.size}"
        # A different PDF than the one indexed -> reset state and re-index.
        if st.session_state.file_key != file_key:
            reset_paper_state()
            with st.spinner("🔄 Reading and indexing PDF..."):
                tmp_path = None
                try:
                    if st.session_state.gemini_handler is None:
                        st.session_state.gemini_handler = GeminiHandler()  # also configures genai
                    # Temp file outside the project folder, deleted after indexing.
                    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
                        tmp.write(uploaded_file.getbuffer())
                        tmp_path = tmp.name
                    pages = extract_pages(tmp_path)
                    index = build_index_from_pages(pages)  # session_state keeps it across reruns

                    st.session_state.pages = pages
                    st.session_state.index = index
                    st.session_state.paper_info = {
                        "file_name": uploaded_file.name,
                        "total_pages": index.num_pages,
                        "num_chunks": len(index.chunks),
                        "embedding_model": index.embedding_model,
                        "preview": pages[0].text[:500] + "...",
                    }
                    st.session_state.file_key = file_key
                    st.session_state.paper_loaded = True
                    st.success(f"✅ Paper indexed: {len(index.chunks)} chunks")
                except Exception as e:
                    st.error(f"❌ Error loading paper: {str(e)}")
                finally:
                    if tmp_path and os.path.exists(tmp_path):
                        os.remove(tmp_path)
    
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
                st.caption(msg.get("sources", ""))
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
                result = st.session_state.gemini_handler.ask(
                    index=st.session_state.index,
                    question=user_question,
                    explanation_level=st.session_state.explanation_level,
                    depth=st.session_state.depth,
                )
                ans = result.answer
                if not result.llm_called:
                    sources = f"Refused before calling the LLM (top score {result.retrieval.top_score:.2f})"
                elif ans.found:
                    sources = "Sources: " + ", ".join(f"p. {p}" for p in ans.citations)
                else:
                    sources = "Not found in the paper"

                st.session_state.chat_messages.append({"role": "user", "content": user_question})
                st.session_state.chat_messages.append(
                    {"role": "assistant", "content": ans.answer, "sources": sources}
                )

                st.markdown("---")
                st.markdown(f"**🤖 Chatbot:** \n\n{ans.answer}")
                st.caption(f"{sources} · {result.latency_s:.1f}s")
                if result.retrieval_query:
                    st.caption(f"Searched as: “{result.retrieval_query}” (rewritten from the chat history)")
                with st.expander("Retrieved chunks"):
                    for h in result.retrieval.hits:
                        rrf = f" · rrf {h.fused:.5f}" if h.fused is not None else ""
                        st.markdown(f"**#{h.rank} · page {h.chunk.page} · cosine {h.score:.3f}{rrf}**")
                        st.text(h.chunk.text[:400] + ("..." if len(h.chunk.text) > 400 else ""))
                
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
                    pages=st.session_state.pages,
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
        
        info = st.session_state.paper_info
        st.write(f"- **Total Pages:** {info.get('total_pages', 'N/A')}")
        st.write(f"- **Chunks indexed:** {info.get('num_chunks', 'N/A')}")
        st.write(f"- **Embedding model:** {info.get('embedding_model', 'N/A')}")
    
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
