from pydantic import BaseModel, Field


class MessageResponse(BaseModel):
    response: str = Field(description = "your response for the customer")
    talk_more: bool = Field(description = "whether to continue the conversation or not." \
        "if the agent has made the decision about the refund, this should be False" \
        "if more conversation is needed, this should be True", default = True)


class PurchaseItem(BaseModel):
    name: str = Field(description = "the name of the item purchased")
