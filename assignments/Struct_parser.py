from pydantic import (
    BaseModel,
    Field,
    EmailStr,
)

from langchain_ollama import ChatOllama
from langchain_core.prompts import ChatPromptTemplate


# 1. Input data
resume_text = """
Rahul Sharma is a Python developer.
He has 2 years of experience.
He knows Python, Django, PostgreSQL and Docker.
His email is rahul@example.com.
"""


# 2. Define Pydantic schema
class Resume(BaseModel):

    name: str = Field(
        description="Full name of the person",
        min_length=3,
        max_length=100,
    )

    email: EmailStr = Field(
        description="Valid email address of the person"
    )

    role: str = Field(
        description="Current professional role",
        min_length=2,
    )

    experience: int = Field(
        description="Years of professional experience",
        ge=0,
        le=60,
    )

    skills: list[str] = Field(
        description="Technical skills of the person",
        min_length=1,
    )


# 3. Initialize local model
model = ChatOllama(
    model="qwen3:1.7b",
    temperature=0,
)


# 4. Create prompt template
prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """
        Extract structured information from the resume.

        Follow the provided schema.
        Do not invent information.
        """
    ),
    (
        "human",
        "{resume}"
    )
])


# 5. Create structured model
structured_model = model.with_structured_output(
    Resume,
    method="json_schema",
)


# 6. Build LCEL chain
chain = prompt | structured_model


# 7. Execute chain
try:

    result = chain.invoke({
        "resume": resume_text
    })

    print("Validated Resume:")
    print(result.model_dump())

    print("\nJSON:")
    print(result.model_dump_json(indent=2))

    print("\nName:", result.name)
    print("Email:", result.email)
    print("Skills:", result.skills)

except Exception as error:

    print("Chain execution failed:")
    print(error)