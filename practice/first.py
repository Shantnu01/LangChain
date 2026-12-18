from typing import Literal

from langchain_core.output_parsers import PydanticOutputParser, StrOutputParser
from langchain_core.prompts import PromptTemplate
from langchain_core.runnables import (
    RunnableBranch,
    RunnableParallel,
    RunnablePassthrough,
)
from pydantic import BaseModel, EmailStr, Field

from langchain_ollama import ChatOllama

model=ChatOllama(
    model="qwen2.5:7b"
)

class UserDetails(BaseModel):
    name: str = Field(min_length=2, description="Sender's name")
    sender_email: EmailStr | None = None


class EmailContent(BaseModel):
    subject: str
    body: str = Field(description="Short summary of the email body")
    tone: str


class EmailSentiment(BaseModel):
    sentiment: Literal["Satisfied", "Dissatisfied", "Neutral"]


parser1 = PydanticOutputParser(pydantic_object=UserDetails)
parser2 = PydanticOutputParser(pydantic_object=EmailContent)
parser3 = PydanticOutputParser(pydantic_object=EmailSentiment)

prompt_1 = PromptTemplate.from_template(
    "Extract the sender's name and email. Use null if the email is missing.\n\n"
    "Email:\n{text}\n\n{format_instructions}",
    partial_variables={"format_instructions": parser1.get_format_instructions()},
)

prompt_2 = PromptTemplate.from_template(
    "Extract the subject, summarize the email body, and identify its tone.\n\n"
    "Email:\n{text}\n\n{format_instructions}",
    partial_variables={"format_instructions": parser2.get_format_instructions()},
)

extract_chain = RunnableParallel(
    details=prompt_1 | model | parser1,
    info=prompt_2 | model | parser2,
)

sentiment_prompt = PromptTemplate.from_template(
    "Classify the sender's sentiment. Use Neutral for routine requests "
    "that express neither satisfaction nor dissatisfaction.\n\n"
    "Email information:\n{info}\n\n{format_instructions}",
    partial_variables={"format_instructions": parser3.get_format_instructions()},
)

sentiment_chain = sentiment_prompt | model | parser3

positive_chain = PromptTemplate.from_template(
    "Write a warm reply thanking the sender for their feedback.\n"
    "Sender: {details}\nEmail: {info}"
) | model | StrOutputParser()

negative_chain = PromptTemplate.from_template(
    "Write an empathetic reply acknowledging the sender's concern.\n"
    "Sender: {details}\nEmail: {info}"
) | model | StrOutputParser()

neutral_chain = PromptTemplate.from_template(
    "Write a brief, polite acknowledgment of the request. "
    "Do not approve or deny it.\n"
    "Sender: {details}\nEmail: {info}"
) | model | StrOutputParser()

branch_chain = RunnableBranch(
    (lambda data: data["sentiment"].sentiment == "Satisfied", positive_chain),
    (lambda data: data["sentiment"].sentiment == "Dissatisfied", negative_chain),
    neutral_chain,
)

main_chain = (
    extract_chain
    | RunnablePassthrough.assign(sentiment=sentiment_chain)
    | branch_chain
)

result = main_chain.invoke({"text": query})
print(result)