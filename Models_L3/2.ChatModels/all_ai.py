from langchain.chat_models import init_chat_model

model1=init_chat_model(
  "openai : model_name",
  temperature=0
)

model2 = init_chat_model(
    "anthropic:YOUR_AVAILABLE_MODEL"
    
)