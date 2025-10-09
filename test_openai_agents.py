import os
import asyncio

# Ensure environment defaults
os.environ.setdefault("OPENAI_API_KEY", "ollama")
os.environ.setdefault("OPENAI_BASE_URL", "http://localhost:11434/v1")

# Set up agents default key and client
from agents import set_default_openai_key, set_default_openai_client
from openai import AsyncOpenAI

set_default_openai_key(os.environ.get("OPENAI_API_KEY"))
client = AsyncOpenAI(base_url=os.environ.get("OPENAI_BASE_URL"), api_key=os.environ.get("OPENAI_API_KEY"))
set_default_openai_client(client)

async def main():
    try:
        resp = await client.chat.completions.create(
            model="llama3.2:3b",
            messages=[{"role": "user", "content": "Hello from test script. Reply in one short line."}],
            max_tokens=64,
        )
        print("MODEL REPLY:")
        print(resp.choices[0].message.content)
    except Exception as e:
        print("ERROR:", type(e), e)

if __name__ == '__main__':
    asyncio.run(main())
