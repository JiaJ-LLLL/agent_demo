import os
from typing import List, Dict
from dotenv import load_dotenv
from openai import OpenAI

load_dotenv()

class HelloAgentsLLM:
    """
    A customized LLM client for the book "Hello Agents".
    It is used to call any service compatible with the OpenAI interface and uses streaming responses by default.
    """
    
    def __init__(self, model: str = None, apiKey: str = None, baseUrl: str = None, timeout: int = None):
        """
        Initialize the client. Prioritize passed parameters; if not provided, load from environment variables.
        """
        self.model = model or os.getenv("MODEL_ID")
        print(f"Using model: {self.model}")
        self.apiKey = apiKey or os.getenv("API_KEY")
        print(f"Using API Key: {'***' + self.apiKey[-4:] if self.apiKey else 'None'}")
        self.baseUrl = baseUrl or os.getenv("BASE_URL")
        print(f"Using Base URL: {self.baseUrl}")
        self.timeout = timeout or int(os.getenv("LLM_TIMEOUT", 60))
        
        if not all([self.model, self.apiKey, self.baseUrl]):
            raise ValueError("Model ID, api key, and base url must be provided or set up in .env file")
        
        self.client = OpenAI(api_key=self.apiKey, base_url=self.baseUrl)
    
    def think(self, messages: List[Dict[str, str]], temperature: float = 0) -> str:
        """
        Call the LLM to think and returns its response
        """
        print(f"Calling {self.model} model...")
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=temperature,
                stream=True
            )
            
            # Handle streaming response
            thinking_content = []
            collected_content = []
            for chunk in response:
                if not chunk.choices:
                    continue
                delta = chunk.choices[0].delta
                
                thinking = getattr(delta, "reasoning_content", "") or ""
                if thinking:
                    print(thinking, end='', flush=True)
                    thinking_content.append(thinking)
                
                content = delta.content or ""
                print(content, end="", flush=True)
                collected_content.append(content)
            print()
            return "".join(thinking_content), "".join(collected_content)
        
        except Exception as e:
            print(f"Error occurred when calling LLM API: {e}")
            
if __name__ == "__main__":
    try:
        llmClient = HelloAgentsLLM()
        messages = [
            {"role": "system", "content": "You are a helpful assistant that writes Python code."},
            {"role": "user", "content": "Write a quicksort algorithm"}
        ]
        
        print("---Calling LLM---")
        _, response_text = llmClient.think(messages)
        
        if response_text:
            print("\n\n--- Complete Model Response ---")
            print(response_text)
    
    except ValueError as e:
        print(e)