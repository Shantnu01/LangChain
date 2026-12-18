from langchain_ollama import ChatOllama
from langchain_core.messages import (
  
  HumanMessage,
  AIMessage
)
from langchain_core.messages import messages_from_dict,messages_to_dict
import json
from langchain_core.prompts import ChatPromptTemplate,load_prompt,MessagesPlaceholder

model=ChatOllama(
  model="qwen3:1.7b",
 temperature=0.7,
 num_predict=1000
)
# Message placeholder used to insert messages inside the prompt
prompt=ChatPromptTemplate.from_messages([
("system","You are a personal Chat Bot."),
MessagesPlaceholder(
variable_name="chat_history",
optional=True
),
("human","{query}")
])

try:
    with open("./Prompts/history.json", "r") as f:
        data = json.load(f)

    chat_history = messages_from_dict(data) if data else []

except (FileNotFoundError, json.JSONDecodeError):
    chat_history = []
while True:
  query=input("User:");
  if query=="Exit":
      break;
  chain=prompt|model
  response =chain.invoke({
      "chat_history":chat_history,
      "query":query
  })

  print("AI : "+response.content)
  chat_history.append(
          HumanMessage(content=query)
      )
  chat_history.append(
    AIMessage(content=response.content)
  )

with open("./Prompts/history.json", "w") as f:
      json.dump(
          messages_to_dict(chat_history),
          f,
          indent=4
      )  
print("Histroy Saved")