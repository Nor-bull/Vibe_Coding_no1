import os
import json
from openai import OpenAI
from pprint import pprint
from dotenv import load_dotenv

load_dotenv()

client = OpenAI(api_key=os.environ.get("OPENAI_API_KEY"))


def replace_in_string(text: str, old: str, new: str) -> dict:
    result = text.replace(old, new)
    return {"original": text, "result": result}


tools = [
    {
        "type": "function",
        "function": {
            "name": "replace_in_string",
            "description": "Replace all occurrences of a substring within a text.",
            "parameters": {
                "type": "object",
                "properties": {
                    "text": {"type": "string", "description": "The input text"},
                    "old": {"type": "string", "description": "Substring to replace"},
                    "new": {"type": "string", "description": "Replacement substring"},
                },
                "required": ["text", "old", "new"],
            },
        },
    }
]

available_functions = {
    "replace_in_string": replace_in_string,
}


def get_completion(messages, model="gpt-4o"):
    response = client.chat.completions.create(
        model=model,
        messages=messages,
        tools=tools,
        tool_choice="auto",
    )

    response_message = response.choices[0].message
    print("First response:", response_message)

    if response_message.tool_calls:
        tool_call = response_message.tool_calls[0]
        function_name = tool_call.function.name
        function_args = json.loads(tool_call.function.arguments)
        tool_id = tool_call.id

        function_to_call = available_functions[function_name]
        function_response = function_to_call(**function_args)
        print("Tool result:", function_response)

        messages.append({
            "role": "assistant",
            "tool_calls": [
                {
                    "id": tool_id,
                    "type": "function",
                    "function": {
                        "name": function_name,
                        "arguments": json.dumps(function_args),
                    },
                }
            ],
        })
        messages.append({
            "role": "tool",
            "tool_call_id": tool_id,
            "name": function_name,
            "content": json.dumps(function_response),
        })

        second_response = client.chat.completions.create(
            model=model,
            messages=messages,
            tools=tools,
            tool_choice="auto",
        )
        return second_response.choices[0].message

    return response_message


messages = [
    {"role": "system", "content": "You are a helpful AI assistant."},
    {
        "role": "user",
        "content": 'Replace every "hello" with "ahoj" in the text: "hello world, hello Claude!"',
    },
]

result = get_completion(messages)
print("--- Full response: ---")
pprint(result)
print("--- Response text: ---")
print(result.content)
