
import os
from openai import OpenAI

client = OpenAI(
    base_url="https://multivac.cs.arizona.edu/v1",
    api_key=os.environ["OPENWEBUI_API_KEY"],
    timeout=120.0,
)

MODEL = "qwen3:14b"
TEMPERATURE = 0.0


def ask_qwen(system_prompt: str, user_prompt: str, temperature: float = None) -> str:
    response = client.chat.completions.create(
        model=MODEL,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=TEMPERATURE if temperature is None else temperature,
    )

    return response.choices[0].message.content
