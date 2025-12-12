import requests
import json

# Configuration
API_URL = "http://localhost:8000/v1/chat/completions"
MODEL = "Qwen/Qwen2.5-1.5B-Instruct"  # or whatever model you're using
MESSAGE = "Hello, how are you?"


def chat_api_call(message: str):
    """
    Make a POST request to the local chat API
    """
    headers = {"Content-Type": "application/json"}

    payload = {
        "model": MODEL,
        "messages": [{"role": "user", "content": message}],
        "temperature": 0.7,
        "max_tokens": 512,
    }

    try:
        response = requests.post(API_URL, json=payload, headers=headers)
        response.raise_for_status()

        result = response.json()
        # print("Response:")
        # print(json.dumps(result, indent=2))
        return result

    except requests.exceptions.ConnectionError:
        print(f"Error: Could not connect to {API_URL}")
    except requests.exceptions.RequestException as e:
        print(f"Error: {e}")
    except json.JSONDecodeError:
        print("Error: Invalid JSON response")


while 1:
    question = input("User : ")
    answer = chat_api_call(question)
    print(
        f"{answer.get("model")} : {answer.get("choices")[0].get("message").get("content")}"
    )
