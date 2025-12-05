import os
import openai

OPENAI_KEY = os.environ.get("OPENAI_API_KEY")

def generate_answer(prompt: str, model: str = "gpt-3.5-turbo", max_tokens: int = 150) -> str:
    """Generate an answer using OpenAI ChatCompletion.
    """
    openai.api_key = OPENAI_KEY
    try:
        response = openai.ChatCompletion.create(
            model=model,
            messages=[
                {"role": "system", "content": "You are a helpful assistant."},
                {"role": "user", "content": prompt}
            ],
            max_tokens=max_tokens,
            temperature=0.0,
        )
        text = response.choices[0].message.content.strip()
        return text
    except Exception as e:
        return f"LLM_ERROR: {e}"    