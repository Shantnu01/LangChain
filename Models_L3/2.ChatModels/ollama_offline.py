from langchain_ollama import ChatOllama

model = ChatOllama(
        model="qwen3:1.7b",
        temperature=0,
    )

response = model.invoke(
        "Explain RAG in simple terms with an example."
    )

print(response.content)