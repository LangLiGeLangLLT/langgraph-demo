import os
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

client = OpenAI(
    api_key=os.getenv("DEEPSEEK_API_KEY"),
    base_url=os.getenv("DEEPSEEK_BASE_URL"),
)

messages = [{"role": "user", "content": "9.11 and 9.8, which is greater?"}]
response = client.chat.completions.create(
    model="deepseek-flash",
    messages=messages,
    stream=True,
    reasoning_effort="high",
    extra_body={"thinking": {"type": "enabled"}},
)

reasoning_content = ""
content = ""
reasoning_started = False
content_started = False

for chunk in response:
    delta = chunk.choices[0].delta

    if delta.reasoning_content:
        if not reasoning_started:
            print("[Reasoning]: ", end="", flush=True)
            reasoning_started = True
        reasoning_content += delta.reasoning_content
        print(delta.reasoning_content, end="", flush=True)

    if delta.content:
        if not content_started:
            if reasoning_started:
                print()
            print("[Answer]: ", end="", flush=True)
            content_started = True
        content += delta.content
        print(delta.content, end="", flush=True)

print()
