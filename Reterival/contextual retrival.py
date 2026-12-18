from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.documents import Document

document = Document(
    page_content="""
    Database Architecture

    PostgreSQL supports B-tree, Hash, GIN and GiST indexes.

    It also supports transactions and MVCC.
    """,
    metadata={
        "source": "database_notes.txt",
        "document_title": "Database Architecture"
    }
)

splitter = RecursiveCharacterTextSplitter(
    chunk_size=100,
    chunk_overlap=20
)

chunks = splitter.split_documents([document])

model = ChatOllama(
    model="qwen3:1.7b",
    temperature=0
)

prompt = ChatPromptTemplate.from_template("""
You are preparing a document chunk for retrieval.

Document:
{document}

Chunk:
{chunk}

Write a concise description explaining the document
and section context needed to understand this chunk.

Do not invent facts.
Return only the description.
""")

context_chain = prompt | model | StrOutputParser()

contextualized_chunks = []

for chunk in chunks:

    context = context_chain.invoke({
        "document": document.page_content,
        "chunk": chunk.page_content
    })

    contextualized_text = (
        f"Context: {context}\n\n"
        f"Original content:\n{chunk.page_content}"
    )

    contextualized_chunks.append(
        Document(
            page_content=contextualized_text,
            metadata=chunk.metadata
        )
    )


for chunk in contextualized_chunks:
    print(chunk.page_content)
    print(chunk.metadata)


