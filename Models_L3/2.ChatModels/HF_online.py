from langchain_huggingface import ChatHuggingFace,HuggingFaceEndpoint ;
import os
from dotenv import load_dotenv


load_dotenv();
hf_token = os.getenv("HF_TOKEN")

if not hf_token:
    raise RuntimeError("HF_TOKEN is missing from .env")

llm=HuggingFaceEndpoint(
  repo_id="meta-llama/Llama-3.1-8B-Instruct",
  task="text-generation",
   huggingfacehub_api_token=hf_token,
)

model=ChatHuggingFace(llm=llm);
response=model.invoke("hello");
print(response.content);
