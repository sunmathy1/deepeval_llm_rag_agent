import requests
import os
from dotenv import load_dotenv

# Load environment variables from .env file
load_dotenv()

def call_chat_bot(prompt: str) -> str:
    """
    Call Google Gemini API with a prompt and return the response.
    
    Args:
        prompt: The text prompt to send to Gemini
        
    Returns:
        The model's response as a string
    """
    # Get API key from environment variable
    api_key = os.getenv("GEMINI_API_KEY")
    
    if not api_key:
        return "[ERROR] GEMINI_API_KEY not found in environment variables"
    
    url = "https://generativelanguage.googleapis.com/v1beta/models/gemini-2.5-flash:generateContent"
    
    headers = {
        "x-goog-api-key": api_key,
        "Content-Type": "application/json"
    }
    
    payload = {
        "contents": [
            {
                "parts": [
                    {
                        "text": prompt
                    }
                ]
            }
        ]
    }
    
    try:
        response = requests.post(url, headers=headers, json=payload, timeout=30)
        response.raise_for_status()
        
        data = response.json()
        
        # Extract the text from Gemini's response structure
        if "candidates" in data and len(data["candidates"]) > 0:
            candidate = data["candidates"][0]
            if "content" in candidate and "parts" in candidate["content"]:
                parts = candidate["content"]["parts"]
                if len(parts) > 0 and "text" in parts[0]:
                    return parts[0]["text"]
        
        return str(data)
        
    except requests.RequestException as e:
        return f"[ERROR] Request failed: {e}"
    except (KeyError, IndexError, ValueError) as e:
        return f"[ERROR] Failed to parse response: {e}"