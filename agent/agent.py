from uuid import uuid4  # to prevent user-chat memory-leaks

from langchain.agents import create_agent
from langchain.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from models import model
from objects import MessageResponse
from prompts import agent_system_prompt
from tools import (
    calculate_refund_amount,
    get_current_date,
    get_user_purchase_history,
    raise_refund_ticket,
)

agent = create_agent(
    model=model,
    system_prompt=agent_system_prompt,
    tools=[
        calculate_refund_amount,
        get_current_date,
        get_user_purchase_history,
        raise_refund_ticket,
    ],
    response_format=MessageResponse,
    checkpointer=InMemorySaver(),
)


def run_conversation():
    config = {"configurable": {"thread_id": str(uuid4())}}  # Langgraph format

    greeting = "hey gimma refund or imma sue yall!"
    print("you: ", greeting)
    message = HumanMessage(content=greeting)
    talk_more = True

    while talk_more:
        response = agent.invoke(
            {"messages": [message]},
            config=config
        )
        structured_response = response["structured_response"]
        print(structured_response.response)
        talk_more = structured_response.talk_more

        if talk_more:
            user_input = input("reply: ")
            message = HumanMessage(content=user_input)

    print("Job is done boss.")

if __name__ == "__main__":
    run_conversation()
