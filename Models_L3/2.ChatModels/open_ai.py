from langchain_openai import ChatOpenAI
 
model =ChatOpenAI(
  model="xyx",
  temperature=0
)

response =model.invoke(
  "adad"
)
print(response.content)