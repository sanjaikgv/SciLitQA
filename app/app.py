"""
SciLitQA - RAG-based Question Answering for Scientific Papers
Clean, modern UI - API keys loaded from .env
"""
import streamlit as st
import os
import tempfile
from pathlib import Path
from dotenv import load_dotenv

# Load environment variables
load_dotenv()
load_dotenv(Path(__file__).parent.parent / ".env")

# Backend config (hidden from UI)
PINECONE_API_KEY = os.getenv("PINECONE_API_KEY", "")
OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
VLLM_URL = os.getenv("VLLM_URL", "http://localhost:8000/v1")
INDEX_NAME = os.getenv("PINECONE_INDEX", "scilitqa")
USE_LOCAL_VLLM = True  # Set to False to use OpenAI

st.set_page_config(
    page_title="SciLitQA", 
    page_icon="📚", 
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Initialize session state
if "current_paper" not in st.session_state:
    st.session_state.current_paper = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []

# Modern dark theme styling
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;500;600;700&display=swap');
    
    .stApp {
        font-family: 'Space Grotesk', sans-serif;
    }
    
    /* Header */
    .main-header {
        background: linear-gradient(135deg, #6366f1 0%, #8b5cf6 50%, #a855f7 100%);
        padding: 1.5rem 2rem;
        border-radius: 16px;
        margin-bottom: 1.5rem;
        box-shadow: 0 4px 20px rgba(99, 102, 241, 0.3);
    }
    .main-header h1 {
        color: white;
        font-size: 2rem;
        font-weight: 700;
        margin: 0;
        display: flex;
        align-items: center;
        gap: 0.5rem;
    }
    .main-header p {
        color: rgba(255,255,255,0.85);
        margin: 0.25rem 0 0 0;
        font-size: 0.95rem;
    }
    
    /* Paper card */
    .paper-card {
        background: linear-gradient(135deg, #1e293b 0%, #0f172a 100%);
        border: 1px solid #334155;
        border-radius: 12px;
        padding: 1rem 1.25rem;
        margin: 1rem 0;
        display: flex;
        align-items: center;
        gap: 0.75rem;
    }
    .paper-card .icon { font-size: 1.5rem; }
    .paper-card .title {
        color: #e2e8f0;
        font-weight: 600;
        font-size: 1rem;
    }
    .paper-card .subtitle {
        color: #94a3b8;
        font-size: 0.8rem;
    }
    
    /* Chat messages */
    .user-message {
        background: linear-gradient(135deg, #3b82f6 0%, #2563eb 100%);
        color: white;
        padding: 1rem 1.25rem;
        border-radius: 16px 16px 4px 16px;
        margin: 0.75rem 0;
        max-width: 85%;
        margin-left: auto;
        box-shadow: 0 2px 10px rgba(59, 130, 246, 0.3);
    }
    
    .assistant-message {
        background: #1e293b;
        border: 1px solid #334155;
        color: #e2e8f0;
        padding: 1.25rem;
        border-radius: 16px 16px 16px 4px;
        margin: 0.75rem 0;
        max-width: 90%;
        line-height: 1.6;
    }
    
    /* Context cards */
    .context-container {
        background: #0f172a;
        border: 1px solid #1e293b;
        border-radius: 12px;
        padding: 1rem;
        margin-top: 1rem;
    }
    .context-header {
        color: #94a3b8;
        font-size: 0.85rem;
        font-weight: 600;
        margin-bottom: 0.75rem;
        display: flex;
        align-items: center;
        gap: 0.5rem;
    }
    .context-item {
        background: #1e293b;
        border-left: 3px solid #6366f1;
        padding: 0.75rem 1rem;
        margin: 0.5rem 0;
        border-radius: 0 8px 8px 0;
        color: #cbd5e1;
        font-size: 0.9rem;
        line-height: 1.5;
    }
    
    /* Upload area */
    .upload-section {
        background: #0f172a;
        border: 2px dashed #334155;
        border-radius: 12px;
        padding: 2rem;
        text-align: center;
        margin: 1rem 0;
        transition: all 0.3s ease;
    }
    .upload-section:hover {
        border-color: #6366f1;
        background: #1e1e2e;
    }
    
    /* Buttons */
    .stButton > button {
        background: linear-gradient(135deg, #6366f1 0%, #8b5cf6 100%);
        color: white;
        border: none;
        padding: 0.75rem 1.5rem;
        border-radius: 10px;
        font-weight: 600;
        transition: all 0.3s ease;
    }
    .stButton > button:hover {
        transform: translateY(-2px);
        box-shadow: 0 4px 15px rgba(99, 102, 241, 0.4);
    }
    
    /* Hide Streamlit elements */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    .stDeployButton {display: none;}
    
    /* Form styling */
    .stTextInput > div > div > input {
        background: #1e293b;
        border: 1px solid #334155;
        border-radius: 10px;
        color: #e2e8f0;
        padding: 0.75rem 1rem;
    }
    .stTextInput > div > div > input:focus {
        border-color: #6366f1;
        box-shadow: 0 0 0 2px rgba(99, 102, 241, 0.2);
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource(show_spinner=False)
def load_models():
    """Load embedding and reranker models."""
    import torch
    from sentence_transformers import CrossEncoder
    from langchain_community.embeddings import HuggingFaceBgeEmbeddings
    
    device = "cuda" if torch.cuda.is_available() else "cpu"
    
    embedding_model = HuggingFaceBgeEmbeddings(
        model_name="BAAI/bge-base-en-v1.5",
        model_kwargs={'device': device},
        encode_kwargs={'normalize_embeddings': True}
    )
    
    reranker_model = CrossEncoder("BAAI/bge-reranker-base", max_length=512, device=device)
    return embedding_model, reranker_model


@st.cache_resource(show_spinner=False)
def init_pinecone():
    """Initialize Pinecone connection."""
    try:
        from pinecone import Pinecone, ServerlessSpec
        pc = Pinecone(api_key=PINECONE_API_KEY)
        
        if INDEX_NAME not in pc.list_indexes().names():
            pc.create_index(
                name=INDEX_NAME, dimension=768, metric="cosine",
                spec=ServerlessSpec(cloud="aws", region="us-east-1")
            )
        return pc.Index(INDEX_NAME)
    except ImportError:
        import pinecone
        pinecone.init(api_key=PINECONE_API_KEY, environment="us-east-1")
        if INDEX_NAME not in pinecone.list_indexes():
            pinecone.create_index(name=INDEX_NAME, dimension=768, metric="cosine")
        return pinecone.Index(INDEX_NAME)


@st.cache_resource(show_spinner=False)
def init_rag_engine(_embedding_model, _reranker_model, _pinecone_index):
    """Initialize RAG engine."""
    from langchain_openai import ChatOpenAI
    from core import RAGEngine
    
    if USE_LOCAL_VLLM:
        llm = ChatOpenAI(
            model="mistralai/Mistral-7B-Instruct-v0.2",
            api_key="EMPTY",
            base_url=VLLM_URL,
            temperature=0.0,
            max_tokens=2048
        )
    else:
        llm = ChatOpenAI(model="gpt-4o-mini", api_key=OPENAI_API_KEY, temperature=0.1)
    
    return RAGEngine(llm, _embedding_model, _reranker_model, _pinecone_index)


def ingest_document(uploaded_file) -> bool:
    """Process and ingest uploaded PDF."""
    from core import DocumentProcessor
    
    with tempfile.NamedTemporaryFile(delete=False, suffix='.pdf') as tmp:
        tmp.write(uploaded_file.getvalue())
        tmp_path = tmp.name
    
    try:
        processor = DocumentProcessor()
        chunks = processor.process_pdf(Path(tmp_path))
        
        embedding_model, _ = load_models()
        pinecone_index = init_pinecone()
        
        texts = [c.page_content for c in chunks]
        vectors = embedding_model.embed_documents(texts)
        
        to_upsert = []
        for i, (chunk, vec) in enumerate(zip(chunks, vectors)):
            to_upsert.append({
                "id": f"{uploaded_file.name}_{i}",
                "values": vec,
                "metadata": {
                    "page_content": chunk.page_content,
                    "raw_text": chunk.metadata.get("raw_text", ""),
                    "parent_text": chunk.metadata.get("parent_text", ""),
                    "source": uploaded_file.name,
                    "section": chunk.metadata.get("section", ""),
                    "doc_title": chunk.metadata.get("doc_title", "")
                }
            })
        
        for i in range(0, len(to_upsert), 100):
            pinecone_index.upsert(vectors=to_upsert[i:i+100])
        
        return True, len(chunks)
            
    except Exception as e:
        return False, str(e)
    finally:
        os.unlink(tmp_path)


def main():
    # Check backend config
    if not PINECONE_API_KEY:
        st.error("⚠️ Missing PINECONE_API_KEY in .env file")
        st.code("PINECONE_API_KEY=your_key_here", language="bash")
        return
    
    # Initialize backend
    try:
        with st.spinner(""):
            embedding_model, reranker_model = load_models()
            pinecone_index = init_pinecone()
            rag = init_rag_engine(embedding_model, reranker_model, pinecone_index)
    except Exception as e:
        st.error(f"❌ Backend error: {e}")
        if USE_LOCAL_VLLM:
            st.info("💡 Make sure vLLM server is running on localhost:8000")
        return
    
    # Header
    st.markdown("""
    <div class="main-header">
        <h1>📚 SciLitQA</h1>
        <p>Ask questions about scientific papers with AI-powered retrieval</p>
    </div>
    """, unsafe_allow_html=True)
    
    # Two column layout
    col_left, col_right = st.columns([1, 2])
    
    # Left column - Upload & Current Paper
    with col_left:
        st.markdown("### 📄 Your Paper")
        
        uploaded_file = st.file_uploader(
            "Upload a research paper",
            type=['pdf'],
            key="pdf_upload",
            label_visibility="collapsed"
        )
        
        if uploaded_file:
            if uploaded_file.name != st.session_state.current_paper:
                with st.spinner(f"Processing {uploaded_file.name}..."):
                    success, result = ingest_document(uploaded_file)
                    if success:
                        st.session_state.current_paper = uploaded_file.name
                        st.session_state.chat_history = []  # Clear chat for new paper
                        st.success(f"✅ Ready! ({result} chunks)")
                    else:
                        st.error(f"Failed: {result}")
        
        # Show current paper
        if st.session_state.current_paper:
            paper_name = st.session_state.current_paper
            short_name = paper_name[:40] + "..." if len(paper_name) > 40 else paper_name
            st.markdown(f"""
            <div class="paper-card">
                <span class="icon">📖</span>
                <div>
                    <div class="title">{short_name}</div>
                    <div class="subtitle">Ready for questions</div>
                </div>
            </div>
            """, unsafe_allow_html=True)
            
            if st.button("🗑️ Clear Paper", use_container_width=True):
                st.session_state.current_paper = None
                st.session_state.chat_history = []
                st.rerun()
        else:
            st.markdown("""
            <div class="upload-section">
                <p style="color: #94a3b8; margin: 0;">📤 Upload a PDF to get started</p>
            </div>
            """, unsafe_allow_html=True)
    
    # Right column - Chat Interface
    with col_right:
        st.markdown("### 💬 Ask Questions")
        
        # Chat history display
        chat_container = st.container()
        with chat_container:
            if not st.session_state.chat_history:
                if st.session_state.current_paper:
                    st.markdown("""
                    <div class="assistant-message">
                        👋 Paper loaded! Ask me anything about it.<br><br>
                        <span style="color: #94a3b8;">Try: "What is the main contribution?" or "Explain the methodology"</span>
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    st.markdown("""
                    <div class="assistant-message">
                        👋 Welcome! Upload a research paper on the left to get started.
                    </div>
                    """, unsafe_allow_html=True)
            else:
                for msg in st.session_state.chat_history:
                    if msg["role"] == "user":
                        st.markdown(f'<div class="user-message">{msg["content"]}</div>', unsafe_allow_html=True)
                    else:
                        st.markdown(f'<div class="assistant-message">{msg["content"]}</div>', unsafe_allow_html=True)
                        if msg.get("contexts"):
                            with st.expander("📚 Sources", expanded=False):
                                for i, ctx in enumerate(msg["contexts"], 1):
                                    preview = ctx[:400] + "..." if len(ctx) > 400 else ctx
                                    st.markdown(f'<div class="context-item"><b>Source {i}</b><br>{preview}</div>', 
                                               unsafe_allow_html=True)
        
        # Query input
        st.markdown("---")
        with st.form("chat_form", clear_on_submit=True):
            query = st.text_input(
                "Your question",
                placeholder="What is the main finding of this paper?",
                label_visibility="collapsed"
            )
            submitted = st.form_submit_button("Send →", use_container_width=True)
        
        if submitted and query:
            if not st.session_state.current_paper:
                st.warning("Please upload a paper first!")
            else:
                # Add user message
                st.session_state.chat_history.append({"role": "user", "content": query})
                
                with st.spinner("Thinking..."):
                    try:
                        answer, contexts = rag.answer_with_contexts(
                            query, 
                            top_k=5,
                            source_filter=st.session_state.current_paper
                        )
                        
                        st.session_state.chat_history.append({
                            "role": "assistant", 
                            "content": answer,
                            "contexts": contexts
                        })
                        
                    except Exception as e:
                        st.session_state.chat_history.append({
                            "role": "assistant",
                            "content": f"❌ Error: {str(e)}"
                        })
                
                st.rerun()


if __name__ == "__main__":
    main()
