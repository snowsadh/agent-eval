from dotenv import load_dotenv
from langchain.chat_models import init_chat_model

load_dotenv()
model = init_chat_model(
    model="gpt-6.2-sol",
    reasoning={"efforts": "medium"}
)

#print(model.invoke("tell me about urself and impress me in 2 sentences"))
