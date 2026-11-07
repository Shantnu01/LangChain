from langchain_ollama import ChatOllama

from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser

prompt1 =PromptTemplate(
  template="Genrate a detailed report on {topic}. ",
  input_variables=["topic"]
)

prompt2=PromptTemplate.from_template(
   """
    Generate a five-point summary of the following text making sure to keep it short while points are one liners:

    {text}
    """
   
)

model=ChatOllama(
  model="qwen3:1.7b"
)

parser=StrOutputParser();

chain=(
  prompt1| model | parser| prompt2 | model |parser 
)

result = chain.invoke({
    "topic": "Unemployment in India"
})

print(result)