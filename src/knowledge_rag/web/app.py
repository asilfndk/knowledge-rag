"""
KnowledgeRAG Streamlit Web Interface.

Run with:
    streamlit run src/knowledge_rag/web/app.py
"""

from knowledge_rag.document import PDFLoader, TextChunker
from knowledge_rag.fusion import FusionStrategy
from knowledge_rag.chain import KnowledgeRAGChain
from langchain_core.documents import Document
import streamlit as st
from pathlib import Path
import sys

# Path setup
project_root = Path(__file__).parent.parent.parent.parent
sys.path.insert(0, str(project_root))


# Page configuration
st.set_page_config(
    page_title="KnowledgeRAG 📚",
    page_icon="🧠",
    layout="wide",
)


# CSS
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        font-weight: bold;
        background: linear-gradient(90deg, #667eea 0%, #764ba2 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
        text-align: center;
        padding: 1rem 0;
    }
</style>
""", unsafe_allow_html=True)


def init_session_state():
    """Initializes session state."""
    if "rag_chain" not in st.session_state:
        st.session_state.rag_chain = None
    if "documents_loaded" not in st.session_state:
        st.session_state.documents_loaded = 0
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []


def initialize_rag():
    """Initializes RAG chain."""
    if st.session_state.rag_chain is None:
        with st.spinner("🔧 Initializing KnowledgeRAG..."):
            st.session_state.rag_chain = KnowledgeRAGChain(
                fusion_strategy=FusionStrategy.WEIGHTED,
            )
    return st.session_state.rag_chain


def render_sidebar():
    """Renders sidebar."""
    with st.sidebar:
        st.markdown("### ⚙️ Settings")

        k_vector = st.slider("Vector Results", 1, 10, 5)
        k_graph = st.slider("Graph Results", 1, 10, 3)
        include_graph = st.checkbox("Include Graph", value=True)

        st.markdown("---")
        st.markdown("### 📊 Statistics")
        st.metric("Documents Loaded", st.session_state.documents_loaded)
        st.metric("Questions Asked", len(st.session_state.chat_history))

        return {"k_vector": k_vector, "k_graph": k_graph, "include_graph": include_graph}


def render_document_upload(rag_chain):
    """Renders document upload section."""
    st.markdown("### 📄 Upload Documents")

    # PDF File Upload
    uploaded_files = st.file_uploader(
        "Upload PDF files",
        type=["pdf"],
        accept_multiple_files=True,
        help="Select one or more PDF files to add to the knowledge base"
    )

    if uploaded_files:
        if st.button("📥 Process Uploaded PDFs", type="primary"):
            with st.spinner("Processing PDFs..."):
                total_docs = 0
                chunker = TextChunker(chunk_size=800, chunk_overlap=150)

                for uploaded_file in uploaded_files:
                    try:
                        # Save temp file
                        import tempfile
                        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                            tmp.write(uploaded_file.getvalue())
                            tmp_path = tmp.name

                        # Load and chunk
                        loader = PDFLoader()
                        docs = loader.load(tmp_path)

                        # Update source metadata
                        for doc in docs:
                            doc.metadata["source"] = uploaded_file.name

                        chunks = chunker.split_documents(docs)
                        rag_chain.add_documents(chunks)
                        total_docs += len(chunks)

                        # Cleanup
                        import os
                        os.unlink(tmp_path)

                        st.success(
                            f"✅ {uploaded_file.name}: {len(chunks)} chunks added")
                    except Exception as e:
                        st.error(f"❌ {uploaded_file.name}: {e}")

                st.session_state.documents_loaded += total_docs
                st.success(f"🎉 Total: {total_docs} document chunks added!")

    st.markdown("---")
    st.markdown("**Or load sample data:**")

    if st.button("📚 Load Sample Data"):
        with st.spinner("Loading..."):
            sample_docs = [
                Document(
                    page_content="Python is a programming language created by Guido van Rossum in 1991. It is known for its simple syntax and readability.",
                    metadata={"source": "python.pdf"}
                ),
                Document(
                    page_content="LangChain is a framework for LLM applications created by Harrison Chase. It provides tools for building RAG systems.",
                    metadata={"source": "langchain.pdf"}
                ),
                Document(
                    page_content="Knowledge Graph is a structured data model representing entities and relationships. Neo4j is a popular graph database.",
                    metadata={"source": "kg.pdf"}
                ),
            ]
            rag_chain.add_documents(sample_docs)
            st.session_state.documents_loaded += len(sample_docs)
            st.success(f"✅ {len(sample_docs)} sample documents added!")


def render_chat(rag_chain, settings):
    """Renders chat interface."""
    st.markdown("### 💬 Ask Questions")

    if st.session_state.documents_loaded == 0:
        st.info("👆 Please load documents first.")
        return

    for msg in st.session_state.chat_history:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])

    if prompt := st.chat_input("Type your question..."):
        st.session_state.chat_history.append(
            {"role": "user", "content": prompt})

        with st.chat_message("user"):
            st.markdown(prompt)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                try:
                    response = rag_chain.ask(
                        prompt,
                        k_vector=settings["k_vector"],
                        k_graph=settings["k_graph"],
                        include_graph=settings["include_graph"],
                    )
                    st.markdown(response.answer)
                    st.session_state.chat_history.append({
                        "role": "assistant",
                        "content": response.answer,
                    })
                except Exception as e:
                    st.error(f"Error: {e}")


def create_app():
    """Main app factory."""
    init_session_state()

    st.markdown('<h1 class="main-header">🧠 KnowledgeRAG</h1>',
                unsafe_allow_html=True)
    st.markdown('<p style="text-align: center; color: #666;">Hybrid Retrieval-Augmented Generation</p>',
                unsafe_allow_html=True)

    settings = render_sidebar()
    rag_chain = initialize_rag()

    tab1, tab2 = st.tabs(["📄 Documents", "💬 Q&A"])

    with tab1:
        render_document_upload(rag_chain)

    with tab2:
        render_chat(rag_chain, settings)


def main():
    """Entry point."""
    create_app()


if __name__ == "__main__":
    main()
