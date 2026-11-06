from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate

model= ChatOllama(
  model="qwen3:1.7b",
  temperature=0.7
)

chat_template=ChatPromptTemplate.from_messages([
  ("system","You are a helpful ai chat bot"),

  ("human","Explain {topic} in simple term.")
])

chain =chat_template|model;
res=chain.invoke({
  "topic":"rag"
})

print(res.content);
