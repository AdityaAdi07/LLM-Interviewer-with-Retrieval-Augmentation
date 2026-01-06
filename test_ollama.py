from openai import OpenAI
import os
import json

# explicit config for testing
base_url = "http://localhost:11434/v1"
api_key = "ollama" # required but ignored

client = OpenAI(
    base_url=base_url,
    api_key=api_key
)

print(f"Testing connection to {base_url}...")

try:
    # 1. List models
    print("Listing models...")
    models = client.models.list()
    available_models = [m.id for m in models.data]
    print(f"Available models: {available_models}")
    
    target_model = "llama3.2"
    if target_model not in available_models and f"{target_model}:latest" not in available_models:
        print(f"WARNING: {target_model} not found exactly. Closest might be needed.")
    
    # 2. Test Generation
    print(f"Testing JSON generation with {target_model}...")
    response = client.chat.completions.create(
        model=target_model,
        messages=[
            {"role": "system", "content": "You are a helpful assistant that outputs only valid JSON."},
            {"role": "user", "content": "Generate a JSON with one key 'status' says 'ok'"}
        ],
        response_format={"type": "json_object"}
    )
    
    content = response.choices[0].message.content
    print(f"Response content: {content}")
    print("Success!")

except Exception as e:
    print(f"FAILED: {e}")
