from langchain_ollama import ChatOllama
from langchain_core.prompts import PromptTemplate

from langchain_core.output_parsers import JsonOutputParser


model=ChatOllama(
  model="qwen3:1.7b",
  temperature=0.6
)

parser=JsonOutputParser()

prompt=PromptTemplate(
  template="""
Give me five facts about {topic}.
{format_instruction}""",
input_variables=["topic"],
partial_variables={
  "format_instruction" : parser.get_format_instruction()
}
)

chain = prompt | model | parser

try:
  result = chain.invoke({
    "topic":"black holes"
  })

  print(result)
  print(type(result))

except Exception as error:
   print("Parsing or execution failed:", error)
