from langchain_ollama import ChatOllama;
from langchain_core.prompts import PromptTemplate

from langchain_core.output_parsers import StrOutputParser

from langchain_core.runnables import RunnableParallel

model=ChatOllama(
  model="qwen3:1.7b",
  temperature=0
)

parser =StrOutputParser()

prompt1=PromptTemplate.from_template(
 "Generate short notes from the given text :{text}." 
)

prompt2=PromptTemplate.from_template(
  "Generate five quiz from the given text :{text}."
)

parallel_chain=RunnableParallel({
  "notes":prompt1|model|parser,
  "quiz":prompt2|model|parser,

})

merge_prompt = PromptTemplate.from_template(
    """
    Combine the following notes and quiz into one document.

    Notes:
    {notes}

    Quiz:
    {quiz}
    """
)

chain=parallel_chain|merge_prompt|model|parser;

text = """
Support Vector Machines are supervised learning algorithms
used for classification, regression and outlier detection.

They work well in high-dimensional spaces.
They use support vectors to define decision boundaries.
They support different kernel functions.
"""

result = chain.invoke({
    "text": text
})

print(result)