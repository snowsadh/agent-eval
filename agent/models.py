from dotenv import load_dotenv
from langchain.chat_models import init_chat_model

load_dotenv()
model = init_chat_model(
    model="gpt-6-luna",
    reasoning={"effort": "low"}
)

if __name__ == "__main__":
    print(model.invoke("tell me about urself and impress me in 2 sentences").text)
