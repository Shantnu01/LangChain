from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
 
from langchain_ollama import OllamaEmbeddings;
from dotenv import load_dotenv
from langchain_chroma import Chroma;
from langchain_groq import ChatGroq;
load_dotenv()
import chroma
 


llm=ChatGroq(
  model="llama-3.3-70b-versatile",
  temperature=0
)
prompt = ChatPromptTemplate.from_template("""
You are a movie recommendation assistant.

Answer the user's question using only the
provided movie context.

If the context does not contain enough information,
say that you don't have enough information.

Context:
{context}

Question:
{question}
""")

def retrieve_context(question: str) -> str:
    docs = chroma.vector_store.similarity_search(
        question,
        k=3
    )

    return "\n\n".join(
        doc.page_content for doc in docs
    )

def answer_question(question: str) -> str:
    context = retrieve_context(question)

    chain = prompt | llm | StrOutputParser()

    return chain.invoke({
        "context": context,
        "question": question
    })

response = answer_question(
    "Recommend movies involving dreams."
)

print(response)