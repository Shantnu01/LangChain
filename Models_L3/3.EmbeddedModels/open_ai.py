from langchain_openai import OpenAIEmbeddings

em=OpenAIEmbeddings(
  model="text-embedding-3-large"
)
query_vector=em.embed_query("how r u ?");
print(query_vector);


documents = [
    "Python is a programming language.",
    "JavaScript is used for web development.",
    "Machine learning learns patterns from data."
]

document_vectors = em.embed_documents(documents)

print(len(document_vectors))