import re
import os

from chapter1.OpenAICompatibleClient import OpenAICompatibleClient
from chapter1.systen_pronmpt import AGENT_SYSTEM_PROMPT
from chapter1.tools import AVAILABLE_TOOLS

# --- 1. Configure LLM client ---
API_KEY = os.getenv("OPENAI_API_KEY")
BASE_URL = os.getenv("OPENAI_BASE_URL")
MODEL_ID = os.getenv("MODEL_ID")
TAVILY_API_KEY = os.getenv("TAVILY_API_KEY")

llm = OpenAICompatibleClient(
    model=MODEL_ID,
    api_key=API_KEY,
    base_url=BASE_URL
)

# --- 2. Initialize ---
user_prompt = "Hello, please help me check today's weather in Beijing, and then recommend a suitable tourist attraction based on the weather."

if __name__ == "__main__":
    prompt_history = [f"User request: {user_prompt}"]

    print(f"User input: {user_prompt}\n" + "="*40)

    # --- 3. Run main loop ---
    for i in range(5):
        print(f"--- Loop {i + 1} ---")
        
        # 3.1 Build Prompt
        full_prompt = "\n".join(prompt_history)
        
        # 3.2 Call LLM for thinking
        llm_output = llm.generate(full_prompt, system_prompt=AGENT_SYSTEM_PROMPT)
        # Truncate extra Thought-Action paris that the model may generate
        match = re.search(r'(Thought:.*?Action:.*?)(?=\n\s*(?:Thought:|Action:|Observation:)|\Z)', llm_output, re.DOTALL)
        
        if match:
            truncated = match.group(1).strip()
            if truncated != llm_output.strip():
                llm_output = truncated
                print("Truncated extra Thought-Action paris")
        print(f"Model output:\n {llm_output}\n")
        prompt_history.append(llm_output)
        
        # 3.3 Parse and execute action
        action_match = re.search(r"Action: (.*)", llm_output, re.DOTALL)
        if not action_match:
            observation = "Error: No action found. Please explicitly use Action: finish(...) or other action."
            observation_str = f'Observation: {observation}'
            print(f"{observation_str}\n" + "=" * 40)
            prompt_history.append(observation_str)
            continue
        action_str = action_match.group(1).strip()
        
        if action_str.startswith("Finish"):
            final_answer = re.match(r"Finish\[(.*)\]").group(1).strip()
            print(f"Task completed, final answer: {final_answer}")
            break
        
        tool_name = re.search(r"(\w+)\(", action_str).group(1)
        args_str = re.search(r"\((.*)\)", action_str).group(1)
        kwargs = dict(re.findall(r'(\w+)="([^"]*)"', args_str))
        
        if tool_name in AVAILABLE_TOOLS:
            observation = AVAILABLE_TOOLS[tool_name](**kwargs)
        else:
            observation = f"Error: Undefined tool '{tool_name}'"
        
        observation_str = f'Observation: {observation}'
        print(f"{observation_str}\n" + "=" * 40)
        prompt_history.append(observation_str)