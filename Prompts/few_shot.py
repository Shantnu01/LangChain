from langchain_core.prompts import ChatPromptTemplate

from langchain_ollama import ChatOllama
prompt = ChatPromptTemplate.from_messages([
    (
        "system",
        """
        Classify customer messages into one category:
        billing, technical, account, general.

        Return only the category.
        """
    ),
    (
        "human",
        """
        Message: My payment was deducted twice.
        Category: billing

        Message: I cannot reset my password.
        Category: account

        Message: My application keeps crashing.
        Category: technical

        Message: {customer_message}
        Category:
        """
    ),
])


model = ChatOllama(
    model="qwen3:1.7b",
    temperature=0,
)

chain = prompt | model

response = chain.invoke({
    "customer_message": "I was charged for a subscription I cancelled."
})

print(response.content)