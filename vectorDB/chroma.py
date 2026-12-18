 
from langchain_ollama import OllamaEmbeddings;
from dotenv import load_dotenv
from langchain_chroma import Chroma;
from langchain_groq import ChatGroq;
load_dotenv()

from langchain_core.documents import Document



llm=ChatGroq(
  model="llama-3.3-70b-versatile",
  temperature=0
)
documents = [
    Document(
        page_content=(
            "A thief enters people's dreams "
            "to steal information."
        ),
        metadata={
            "title": "Inception",
            "genre": "Sci-Fi",
            "year": 2010
        }
    ),

    Document(
        page_content=(
            "Astronauts travel through a wormhole "
            "to find a new home for humanity."
        ),
        metadata={
            "title": "Interstellar",
            "genre": "Sci-Fi",
            "year": 2014
        }
    ),

    Document(
        page_content=(
            "An astronaut struggles to survive "
            "alone on Mars."
        ),
        metadata={
            "title": "The Martian",
            "genre": "Adventure",
            "year": 2015
        }
    ),

    Document(
        page_content=(
            "A detective investigates a mysterious "
            "psychiatric facility on an island."
        ),
        metadata={
            "title": "Shutter Island",
            "genre": "Thriller",
            "year": 2010
        }
    )
]


ids = [
    "movie_001",
    "movie_002",
    "movie_003",
    "movie_004"
]


embeddings=OllamaEmbeddings(
  model="nomic-embed-text"
)
# for one query:
vector=embeddings.embed_query(
  "Movies about exploring dreams."
)

# for doc
vectors=embeddings.embed_documents(
 [doc.page_content for doc in documents]
)


vector_store=Chroma(
  collection_name="Movie_collection", #table name
  embedding_function=embeddings,  #model to use
  persist_directory="./chroma_db"  #file name to store data
)


# automatically extract doc ,generate embeddings using ollama,store vector in file
vector_store.add_documents(
    documents=documents,
    ids=ids
)

# Similarity Search

query = "Movies involving dreams and the human mind";

results=vector_store.similarity_search(
  query,
  k=2
)
# results = vector_store.similarity_search_with_score(
#     query,
#     k=2
# )

 
for doc in results:
    print("Movie:", doc.metadata["title"])
    print("Description:", doc.page_content)
    print("Metadata:", doc.metadata)
    # print("Distance:", score)
    print("-" * 50)

# Filtering
res=vector_store.similarity_search(
  query,
  k=2,
  filter={
      "genre":"Sci-Fi"
  }
)

for doc in res:
    print(doc.metadata["title"])


updt= Document(
    page_content=(
        "A skilled thief enters shared dream worlds "
        "to plant an idea inside someone's mind."
    ),
    metadata={
        "title": "Inception",
        "genre": "Sci-Fi",
        "year": 2010
    }
)

vector_store.update_documents(
    ids=["movie_001"],
    documents=[updt]
)


vector_store.delete(
    ids=["movie_004"]
)