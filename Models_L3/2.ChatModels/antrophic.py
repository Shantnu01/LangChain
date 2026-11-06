from dotenv import load_dotenv
from langchain_anthropic import ChatAnthropic

load_dotenv()
model =ChatAnthropic(
  model="claude-3-5-sonnet-latest",
  temperature=0
)

response =model.invoke("abc");

print(response.content);