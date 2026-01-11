# KnowledgeRAG

A **Hybrid Retrieval-Augmented Generation** system combining vector search and knowledge graph traversal for enhanced question answering.

![Python](https://img.shields.io/badge/Python-3.11+-blue.svg)
![LangChain](https://img.shields.io/badge/LangChain-0.3+-green.svg)
![License](https://img.shields.io/badge/License-MIT-yellow.svg)

## 🎯 Overview

KnowledgeRAG implements a **hybrid retrieval** approach that combines:
- **Vector Search**: Semantic similarity using embeddings (ChromaDB)
- **Graph Search**: Structural relationships using knowledge graphs (Neo4j)
- **Fusion Strategies**: Multiple methods to combine results (Weighted, RRF, Interleave)

This approach provides more accurate and contextually rich answers compared to traditional RAG systems.

## 🏗️ Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                         Query                               │
└───────────────────────────┬─────────────────────────────────┘
                            │
        ┌───────────────────┼───────────────────┐
        │                   │                   │
        ▼                   │                   ▼
┌───────────────┐           │           ┌───────────────┐
│    Vector     │           │           │     Graph     │
│   Retriever   │           │           │   Retriever   │
│  (ChromaDB)   │           │           │    (Neo4j)    │
└───────┬───────┘           │           └───────┬───────┘
        │                   │                   │
        └───────────────────┼───────────────────┘
                            │
                            ▼
                    ┌───────────────┐
                    │    Fusion     │
                    │   (Weighted)  │
                    └───────┬───────┘
                            │
                            ▼
                    ┌───────────────┐
                    │      LLM      │
                    │   (Ollama)    │
                    └───────┬───────┘
                            │
                            ▼
                    ┌───────────────┐
                    │    Answer     │
                    └───────────────┘
```

## 📦 Project Structure

```
knowledge-rag-learning/
├── src/
│   └── knowledge_rag/
│       ├── config/              # Configuration management
│       │   └── settings.py      # Pydantic settings
│       ├── core/                # Core components
│       │   ├── embeddings.py    # Embedding factory
│       │   ├── exceptions.py    # Custom exceptions
│       │   └── llm.py           # LLM factory
│       ├── document/            # Document processing
│       │   ├── chunker.py       # Text chunking
│       │   └── loader.py        # PDF loading
│       ├── extraction/          # Information extraction
│       │   ├── entity.py        # Entity extraction
│       │   └── relation.py      # Relation extraction
│       ├── retrieval/           # Retrieval components
│       │   ├── graph.py         # Graph retriever
│       │   └── vector.py        # Vector retriever
│       ├── fusion/              # Result fusion
│       │   └── strategies.py    # Fusion strategies
│       ├── knowledge_graph/     # Graph management
│       │   ├── manager.py       # Neo4j manager
│       │   └── schema.py        # Graph schema
│       ├── chain/               # RAG chain
│       │   └── rag.py           # Main RAG chain
│       └── web/                 # Web interface
│           └── app.py           # Streamlit app
├── tests/                       # Unit tests
│   ├── conftest.py
│   └── unit/
├── docker/                      # Docker configs
├── docs/                        # Documentation
├── requirements.txt
├── pytest.ini
└── README.md
```

## 🚀 Quick Start

### Prerequisites

- Python 3.11+
- [Ollama](https://ollama.ai/) installed locally
- Docker (optional, for Neo4j)

### Installation

1. **Clone the repository**
```bash
git clone https://github.com/yourusername/knowledge-rag-learning.git
cd knowledge-rag-learning
```

2. **Create virtual environment**
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. **Install dependencies**
```bash
pip install -r requirements.txt
```

4. **Pull Ollama models**
```bash
ollama pull deepseek-r1
ollama pull nomic-embed-text
```

5. **(Optional) Start Neo4j**
```bash
cd docker
docker-compose up -d
```

### Usage

#### Python API

```python
from knowledge_rag.chain import KnowledgeRAGChain
from langchain_core.documents import Document

# Initialize the chain
chain = KnowledgeRAGChain()

# Add documents
docs = [
    Document(page_content="Python was created by Guido van Rossum in 1991."),
    Document(page_content="LangChain is a framework for LLM applications."),
]
chain.add_documents(docs)

# Ask questions
response = chain.ask("Who created Python?")
print(response.answer)
```

#### Web Interface

```bash
PYTHONPATH=src streamlit run src/knowledge_rag/web/app.py
```

Then open http://localhost:8501 in your browser.

## 🔧 Configuration

Configuration is managed through environment variables or a `.env` file:

```env
# Ollama
OLLAMA_BASE_URL=http://localhost:11434
OLLAMA_MODEL=deepseek-r1
OLLAMA_EMBED_MODEL=nomic-embed-text

# Neo4j (optional)
NEO4J_URI=bolt://localhost:7687
NEO4J_USER=neo4j
NEO4J_PASSWORD=your_password

# ChromaDB
CHROMA_PERSIST_DIR=./data/chroma
CHROMA_COLLECTION=knowledge_rag

# RAG Settings
CHUNK_SIZE=800
CHUNK_OVERLAP=150
RETRIEVAL_K=5
VECTOR_WEIGHT=0.6
GRAPH_WEIGHT=0.4
```

## 🔀 Fusion Strategies

KnowledgeRAG supports multiple fusion strategies:

| Strategy | Description |
|----------|-------------|
| `SIMPLE` | Concatenates vector and graph results |
| `WEIGHTED` | Applies weights to scores before ranking |
| `RECIPROCAL_RANK` | Uses RRF algorithm for robust ranking |
| `INTERLEAVE` | Alternates between vector and graph results |

```python
from knowledge_rag.fusion import FusionStrategy

chain = KnowledgeRAGChain(fusion_strategy=FusionStrategy.RECIPROCAL_RANK)
```

## 🧪 Testing

Run the test suite:

```bash
pytest tests/ -v
```

Run with coverage:

```bash
pytest tests/ --cov=knowledge_rag --cov-report=html
```

## 📚 Modules

### Document Processing
- **PDFLoader**: Extracts text from PDF files
- **TextChunker**: Splits text into chunks with configurable strategies

### Extraction
- **EntityExtractor**: Extracts entities (Person, Technology, Organization, etc.)
- **RelationExtractor**: Extracts relationships between entities

### Retrieval
- **VectorRetriever**: ChromaDB-based semantic search
- **GraphRetriever**: Neo4j-based structural search

### Fusion
- **ContextFusion**: Combines results using configurable strategies

### Chain
- **KnowledgeRAGChain**: Main RAG pipeline orchestrator

## 🤝 Contributing

Contributions are welcome! Please feel free to submit a Pull Request.

1. Fork the repository
2. Create your feature branch (`git checkout -b feature/amazing-feature`)
3. Commit your changes (`git commit -m 'Add amazing feature'`)
4. Push to the branch (`git push origin feature/amazing-feature`)
5. Open a Pull Request

## 📄 License

This project is licensed under the MIT License - see the [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- [LangChain](https://langchain.com/) - LLM framework
- [Ollama](https://ollama.ai/) - Local LLM runtime
- [ChromaDB](https://www.trychroma.com/) - Vector database
- [Neo4j](https://neo4j.com/) - Graph database
- [Streamlit](https://streamlit.io/) - Web interface
