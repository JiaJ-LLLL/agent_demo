import re

from chapter4.llm_client import HelloAgentsLLM
from ToolExecutor import ToolExecutor
from tools import search
from prompt import REACT_PROMPT_TEMPLATE


class ReActAgent:
    def __init__(self, llm_client: HelloAgentsLLM, tool_executor: ToolExecutor, max_steps: int = 10):
        self.llm_client = llm_client
        self.tool_executor = tool_executor
        self.max_steps = max_steps
        self.history = []
    
    def run(self, question: str):
        """
        Run ReAct agent to answer a question
        """
        self.history = []
        current_step = 0
        
        while current_step < self.max_steps:
            current_step += 1
            print(f"--- Step {current_step} ---")
            
            tool_desc = self.tool_executor.get_available_tools()
            history_str = "\n".join(self.history)
            
            prompt = REACT_PROMPT_TEMPLATE.format(
                tools=tool_desc,
                question=question,
                history=history_str,
            )
            messages = [
                {'role': "user", 'content': prompt}
            ]
            
            # Call LLM to think 
            _, response = self.llm_client.think(messages=messages)
            
            if not response:
                print("response")
                print("Error: LLM failed to return a valid message")
                break
            
            # Parse LLM output
            thought, action = self._parse_output(response)
            
            if thought:
                print(f"Thought: {thought}")
            
            if not action:
                print("Warning: Failed to parse valid Action, process terminated.")
            
            if action.startswith("Finish"):
                match = re.search(r"Finish\[(.*)\]", action, re.DOTALL)
                if match:
                    final_answer = match.group(1).strip()
                    print(f"Final Answer: {final_answer}")
                else:
                    print(f"Warning: Could not parse final answer from: {action}")
                break
            
            tool_name, tool_param = self._parse_action(action)
            
            if not tool_name or not tool_param:
                print("Warning: no invalid tool name or tool param, skiped.")
                continue
            
            print(f"Action: {tool_name}[{tool_param}]")
            
            tool_function = self.tool_executor.get_tool(tool_name)
            if not tool_function:
                observation = f"Error: Tool named '{tool_name}' not found."
            else:
                observation = tool_function(tool_param)

            # Integration observation result
            print(f"Observation: {observation}")
            
            self.history.append(f"Action: {action}")
            self.history.append(f"Observation: {observation}")
        # Loop ends
        print("Maximum steps reached, process terminated.")
        return None
    
    def _parse_output(self, text: str):
        """
        Parse LLM output to extract Thought and Action.
        """
        # Thought: match until Action: or end of text
        thought_match = re.search(r"Thought:\s*(.*?)(?=\nAction:|$)", text, re.DOTALL)
        # Action: match until end of text
        action_match = re.search(r"Action:\s*(.*?)$", text, re.DOTALL)
        
        thought = thought_match.group(1).strip() if thought_match else None
        action = action_match.group(1).strip() if action_match else None
        
        return thought, action
    
    def _parse_action(self, action_text: str):
        """
        Prase action string to extract tool name and input
        """
        match = re.match(r"(\w+)\[(.*)\]", action_text, re.DOTALL)

        if match:
            # Tool name, param
            return match.group(1), match.group(2)
        return None, None


if __name__ == "__main__":
    llm_client = HelloAgentsLLM()
    tool_executor = ToolExecutor()
    search_description = "A web search engine. Use this tool when you need to answer questions about current events, facts, and information not found in your knowledge base."
    tool_executor.register_tool("Search", search_description, search)
    agent = ReActAgent(llm_client, tool_executor)
    
    agent.run("What is Huawei latest phone model and main selling points")