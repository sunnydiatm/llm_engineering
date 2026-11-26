import os
import json

from dotenv import load_dotenv
from openai import OpenAI

load_dotenv(override=True)

load_dotenv(override=True)
openrouter_api_key = os.getenv('OPENROUTER_API_KEY')
gemini_api_key = os.getenv('GEMINI_API_KEY')
#MODEL = "openrouter/free"
#openai = OpenAI(api_key=openrouter_api_key, base_url="https://openrouter.ai/api/v1")

MODEL = "llama3.2"
openai = OpenAI(api_key="api_key", base_url="http://localhost:11434/v1")

def get_ticket_price(city):
    price = "$899"
    print(f"Getting ticket price for city {city} is {price}")
    return price


def handle_tool_calls(message):
    print("Started handling tool calls")
    responses = []
    for tool_call in message.tool_calls:
        if tool_call.function.name == "get_ticket_price":
            arguments = json.loads(tool_call.function.arguments)
            print(f"Arguments: {arguments}")
            city = arguments.get('destination_city')
            price_details = get_ticket_price(city)
            responses.append({
                "role": "tool",
                "content": price_details,
                "tool_call_id": tool_call.id
            })

    return responses


price_function = {
    "name": "get_ticket_price",
    "description": "Get the price of a return ticket to the destination city.",
    "parameters": {
        "type": "object",
        "properties": {
            "destination_city": {
                "type": "string",
                "description": "The city that the customer wants to travel to",
            },
        },
        "required": ["destination_city"],
        "additionalProperties": False
    }
}


tools = [{"type": "function", "function": price_function}]


def invoke_llm(messages):
    print("Started calling LLM")
    return openai.chat.completions.create(model=MODEL, messages=messages, tools=tools)

def chat(message, history):
    print("Started processing message:")
    system_message = """
    You are a helpful assistant for an Airline called FlightAI.
    Give short, courteous answers, no more than 1 sentence.
    Always be accurate. If you don't know the answer, say so.
    """
    history = [{"role": h["role"], "content": h["content"]} for h in history]
    messages = [{"role": "system", "content": system_message}] + history + [{"role": "user", "content": message}]
    response = invoke_llm(messages)

    while response.choices[0].finish_reason == "tool_calls":
        message = response.choices[0].message
        responses = handle_tool_calls(message)
        messages.append(message)
        messages.extend(responses)
        response = invoke_llm(messages)

    return response.choices[0].message.content

history = [{"role": "system", "content": "Hi there, how are you?"}]
response = chat("Hi there, I want to travel to Tokyo, can you tell me the ticket price of Tokyo", history)
print("Final response is:", response)