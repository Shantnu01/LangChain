from langchain_core.messages import (
  SystemMessage,
  HumanMessage,
  AIMessage
)
from langchain_ollama import ChatOllama


model = ChatOllama(
    model="qwen3:1.7b",
    temperature=0,
)


message=[
  SystemMessage(
    content="You are a helpful ai med bot."
  ),
  HumanMessage(
    content="Tell me about alzihmers"
  )
]


response = model.invoke(message)

print(response.content)