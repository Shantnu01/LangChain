from pydantic import BaseModel, Field,ValidationError

from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import PydanticOutputParser

 
from langchain_ollama import ChatOllama


class Person(BaseModel):
    name: str = Field(description="Person's full name")
    age: int = Field(description="Person's age")


parser = PydanticOutputParser(
    pydantic_object=Person
)
model = ChatOllama(
    model="qwen3:1.7b",
    temperature=0,
)

 

prompt = PromptTemplate(
    template="""
Extract the person's name and age.

Return only the requested JSON structure.

{format_instructions}

Text:
{text}
""",
    input_variables=["text"],
    partial_variables={
        "format_instructions": parser.get_format_instructions()
    },
)

chain = prompt | model  | parser

result = chain.invoke({
    "text": "Rahul Sharma is 22 years old."
})

print(result.model_dump_json())

print(type(result))


try:
    student = Person.model_validate(result)
    print(student)

except ValidationError as error:
    print("Validation failed:")
    print(error)
    
except Exception as error:
    print("Chain failed:", error)