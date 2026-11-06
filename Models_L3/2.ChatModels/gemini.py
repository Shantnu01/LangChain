from langchain_google_genai import ChatGoogleGenerativeAI

model = ChatGoogleGenerativeAI(
    model="gemini-1.5-pro"
)

response = model.invoke("Explain machine learning")

print(response.content)