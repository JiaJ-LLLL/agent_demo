import os
from openai import OpenAI

class OpenAICompatibleClient:
    """
    A client for calling any LLM service compatible with the OpenAI interface.
    """
    def __init__(self, model: str, api_key: str, base_url: str):
        self.model = model
        self.client = OpenAI(api_key=api_key, base_url=base_url)


    def generate(self, prompt: str, system_prompt: str):
        print("Calling large language model...")
        try:
            messages = [
                {'role': 'system', 'content': system_prompt},
                {'role': 'user', 'content': prompt}
            ]
            response = self.client.chat.completions.create(
                model = self.model,
                messages = messages,
                stream = False
            )
            answer = response.choices[0].message.content or ""
            print("Large language model responded successfully.")
            return answer
        except Exception as e:
            return f"Error: {e}"

# def main():
#     # 1. Load config from environment variables
#     api_key = os.getenv("OPENAI_API_KEY")
#     base_url = os.getenv("OPENAI_BASE_URL")
#     # model = os.getenv("MODEL_ID")
#     model = 'glm-4.5-flash'

#     # 2. Basic validation
#     if not api_key:
#         raise ValueError("❌ OPENAI_API_KEY is not set")

#     print("✅ Config loaded:")
#     print(f"Model: {model}")
#     print(f"Base URL: {base_url}")

#     # 3. Create client
#     client = OpenAICompatibleClient(
#         model=model,
#         api_key=api_key,
#         base_url=base_url
#     )

#     # 4. Prepare test input
#     system_prompt = "You are a helpful assistant."
#     prompt = "Explain what a database index is in one sentence."

#     # 5. Call model
#     response = client.generate(prompt, system_prompt)

#     # 6. Print result
#     print("\n===== MODEL RESPONSE =====")
#     print(response)


# # -------------------------
# # ENTRY POINT
# # -------------------------
# if __name__ == "__main__":
#     main()