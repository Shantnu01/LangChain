from langchain_ollama import ChatOllama
from langchain_core.prompts import PromptTemplate,load_prompt

model = ChatOllama(
    model="qwen3:1.7b",
    temperature=0.7
)

prompt = PromptTemplate(
    template="Explain {topic}. Include {level} level RAG.",
    input_variables=["topic", "level"]
)

prompt.save("prompt.json")



chain = prompt | model

response = chain.invoke({
    "topic": "gen ai",
    "level": "intermediate"
})


print(response.content)