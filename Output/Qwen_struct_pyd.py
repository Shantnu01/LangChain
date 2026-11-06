from langchain_ollama import ChatOllama
from pydantic import BaseModel,Field
from typing import Literal

class Review(BaseModel):
   summary:str=Field(
      description="Short summary of the product review"
   )

   sentiment : Literal[
      "pos",
      "neg",
      "neutral"
   ]

   pros: list[str]

   cons: list[str]

   reviewer_name: str | None = None


model=ChatOllama(
   model="qwen3:1.7b",
   temperature=0
)

structured_model =model.with_structured_output(
   Review,
   method="json_schema"
)

review_text = """
I bought a laptop recently.

The performance is excellent.
The battery lasts around 10 hours.
The display is beautiful.

However, the laptop is expensive
and gets hot during gaming.

Review by Rahul.
"""

result=structured_model.invoke(review_text);

# 6. Access validated fields
print("Summary:", result.summary)
print("Sentiment:", result.sentiment)
print("Pros:", result.pros)
print("Cons:", result.cons)
print("Reviewer:", result.reviewer_name)

print("\nPython type:", type(result))


# 7. Serialize as JSON
print("\nJSON:")
print(result.model_dump_json(indent=2))