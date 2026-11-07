from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableBranch, RunnableLambda,RunnablePassthrough
from typing import Literal 
from pydantic import  BaseModel,Field
from langchain_core.output_parsers import StrOutputParser
from langchain_ollama import ChatOllama



class Feedback(BaseModel):
  sentiment:Literal["positive","negative"]=Field(
   description ="Sentiment of the customer feedback"
  )

model = ChatOllama(
    model="qwen3:1.7b",
    temperature=0
)

parser = StrOutputParser()

classifier_prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        "Classify customer feedback as positive or negative. "
        "Choose the most appropriate sentiment."
    ),
    (
        "human",
        "{feedback}"
    )
])

classifier = model.with_structured_output(
  Feedback,
  method="json_schema"
)

classifier_chain = classifier_prompt | classifier

positive_prompt = ChatPromptTemplate.from_template(
    "Write a polite thank-you response to this feedback:\n{feedback}"
)

negative_prompt = ChatPromptTemplate.from_template(
    "Write a professional apology response to this feedback:\n{feedback}"
)


positive_chain = positive_prompt | model | parser

negative_chain = negative_prompt | model | parser 


branch_chain = RunnableBranch(
    (
        lambda x: x["sentiment"].sentiment == "positive",
        positive_chain
    ),
    (
        lambda x: x["sentiment"].sentiment == "negative",
        negative_chain
    ),
    RunnableLambda(
        lambda x: "Could not determine sentiment."
    )
)


chain = (
    RunnablePassthrough.assign(
        sentiment=classifier_chain
    )
    | branch_chain
)

result = chain.invoke({
    "feedback": "This is a bad phone."
})

print(result)