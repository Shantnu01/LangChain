from langchain_huggingface import HuggingFaceEmbeddings
from sklearn.metrics.pairwise import cosine_similarity
from dotenv import load_dotenv

load_dotenv();
embedding = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

documents = [
    "Virat Kohli is an Indian cricketer known for aggressive batting.",
    "MS Dhoni is a former Indian captain famous for finishing skills.",
    "Sachin Tendulkar holds many batting records.",
    "Rohit Sharma is known for elegant batting.",
    "Jasprit Bumrah is an Indian fast bowler known for yorkers."
]

query="Tell me about bumrah";
documents_vec=embedding.embed_documents(documents);
query_vec=embedding.embed_query(query);

sc=cosine_similarity(
  [query_vec],documents_vec
)[0];
best_index = sc.argmax()

print(f"Best Score: {sc[best_index]:.4f}")
print(f"Best Document: {documents[best_index]}")



