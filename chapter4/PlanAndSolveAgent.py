import ast

from llm_client import HelloAgentsLLM
from prompt import PLANNER_PROMPT_TEMPLATE, EXECUTOR_PROMPT_TEMPLATE

class Planner:
    def __init__(self, llm_client: HelloAgentsLLM):
        self.llm_client = llm_client
    
    def plan(self, question: str):
        """
        Generate a plan for the given question
        """
        prompt = PLANNER_PROMPT_TEMPLATE.format(question=question)
        messages = [{'role': "user", 'content': prompt}]
        
        print("--- Generating Plan ---")
        _, response_text = self.llm_client.think(messages=messages) or ""
        
        print(f"✅ Plan Generated:\n{response_text}")
        
        # Parse the list string output by LLM
        try:
            # Find content between ```python and ```
            plan_str = response_text.split("```python")[1].split("```")[0].strip()
            # Use ast.literal_eval to safely execute the string and convert it to a Python list
            plan = ast.literal_eval(plan_str)
            return plan if isinstance(plan, list) else []
        except (ValueError, SyntaxError, IndexError) as e:
            print(f"❌ Error parsing plan: {e}")
            print(f"Raw response: {response_text}")
            return []
        except Exception as e:
            print(f"❌ Unknown error occurred while parsing plan: {e}")
            return []

class Executor:
    def __init__(self, llm_client: HelloAgentsLLM):
        self.llm_client = llm_client
    
    
    def execute(self, question: str, plan: list[str]) -> str:
        """
        Execute step by step according to the plan and solve the problem.
        """
        history = "" # stores the historical steps and results
        
        print("\n--- Executing Plan ---")
        
        for i, step in enumerate(plan):
            print(f"\n-> Executing step {i+1}/{len(plan)}: {step}")
            
            prompt = EXECUTOR_PROMPT_TEMPLATE.format(
                question=question,
                plan=plan,
                history=history if history else "None",
                current_step=step
            )
            
            messages = [{'role': "user", 'content': prompt}]
            
            _, response_text = self.llm_client.think(messages=messages) or ""
            # Update history for the next step
            history += f"Step {i+1}: {step}\nResult: {response_text}\n\n"
            
            print(f"✅ Step {i+1} completed, result: {response_text}")
        
        # After executing all steps, the final answer is expected to be in the last response
        final_answer = response_text
        return final_answer

class PlanAndSolveAgent:
    
    def __init__(self, llm_client: HelloAgentsLLM, planner: Planner, executor: Executor):
        self.llm_client = llm_client
        self.planner = planner
        self.executor = executor
    
    def run(self, question: str):
        """
        Run the agent's complete process: plan first, then execute.
        """
        print(f"Question: {question}")
        
        print(f"\n--- Starting to Process Question ---\nQuestion: {question}")
        
        plan = self.planner.plan(question)
        
        if not plan:
            print("\n--- Task Terminated --- \nUnable to generate valid action plan.")
            return
        
        final_answer = self.executor.execute(question, plan)
        print(f"\n--- Task Completed ---\nFinal Answer: {final_answer}")


if __name__ == "__main__":
    llm_client = HelloAgentsLLM()
    planner = Planner(llm_client)
    executor = Executor(llm_client)
    agent = PlanAndSolveAgent(llm_client, planner, executor)
    
    agent.run("A fruit store sold 15 apples on Monday. The number of apples sold on Tuesday was twice that of Monday. The number sold on Wednesday was 5 fewer than Tuesday. How many apples were sold in total over these three days?")