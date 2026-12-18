
from langchain_core.documents import Document
from langchain_ollama import OllamaEmbeddings
from langchain_chroma import Chroma
from langchain_community.retrievers import BM25Retriever
from langchain_classic.retrievers import EnsembleRetriever


# -----------------------------------
# 1. Sample documents
# -----------------------------------

documents = [
    Document(
        page_content="JWT authentication uses access tokens to authorize API requests.",
        metadata={"topic": "authentication", "source": "auth_1"}
    ),
    Document(
        page_content="Refresh tokens are used to generate new access tokens after expiration.",
        metadata={"topic": "authentication", "source": "auth_2"}
    ),
    Document(
        page_content="Redis is an in-memory database commonly used for caching and session management.",
        metadata={"topic": "database", "source": "redis_1"}
    ),
    Document(
        page_content="PostgreSQL supports relational data, indexing, transactions, and JSONB.",
        metadata={"topic": "database", "source": "postgres_1"}
    ),
    Document(
        page_content="BM25 is a sparse retrieval algorithm that ranks documents based on keyword relevance.",
        metadata={"topic": "search", "source": "bm25_1"}
    ),
    Document(
        page_content="Vector search uses embeddings to find semantically similar documents.",
        metadata={"topic": "search", "source": "vector_1"}
    ),
    Document(
        page_content="Hybrid search combines keyword search and vector search to improve retrieval.",
        metadata={"topic": "search", "source": "hybrid_1"}
    ),
]


# -----------------------------------
# 2. Initialize embedding model
# -----------------------------------

embeddings = OllamaEmbeddings(
    model="nomic-embed-text"
)


# -----------------------------------
# 3. Initialize Chroma vector store
# -----------------------------------

vector_store = Chroma(
    collection_name="hybrid_search_demo",
    embedding_function=embeddings,
    persist_directory="./chroma_db"
)

# Stable IDs for our documents
document_ids = [
    doc.metadata["source"] for doc in documents
]

# Replace these demo records if the script is rerun
vector_store.delete(ids=document_ids)

# Store documents and their embeddings
vector_store.add_documents(
    documents=documents,
    ids=document_ids
)


# -----------------------------------
# 4. Create Dense Retriever
# -----------------------------------

dense_retriever = vector_store.as_retriever(
    search_kwargs={"k": 3}
)


# -----------------------------------
# 5. Create Sparse Retriever (BM25)
# -----------------------------------

bm25_retriever = BM25Retriever.from_documents(
    documents
)

bm25_retriever.k = 3


# -----------------------------------
# 6. Combine both retrievers
# -----------------------------------

hybrid_retriever = EnsembleRetriever(
    retrievers=[
        bm25_retriever,
        dense_retriever
    ],
    weights=[0.4, 0.6]
)


# -----------------------------------
# 7. Perform Hybrid Search
# -----------------------------------

query = "How does JWT refresh token authentication work?"

results = hybrid_retriever.invoke(query)


# -----------------------------------
# 8. Display Results
# -----------------------------------

print("\nHYBRID SEARCH RESULTS")
print("=" * 60)

for index, doc in enumerate(results, start=1):
    print(f"\nResult {index}")
    print(f"Content: {doc.page_content}")
    print(f"Metadata: {doc.metadata}")
    print("-" * 60)
