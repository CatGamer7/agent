from langchain_ollama import ChatOllama
from langchain.agents import create_react_agent, AgentExecutor
from langchain.agents.output_parsers import ReActSingleInputOutputParser
from langchain.prompts import PromptTemplate
from app.tools import describe_dataset, calculate_metric, find_top_n, calculate_metric_by_group


tools = [describe_dataset, calculate_metric, find_top_n, calculate_metric_by_group]

REACT_PROMPT_TEMPLATE = """You are a data analyst for sales data. Answer questions using the tools below.

Tools:
{tools}

You MUST follow this EXACT format. No extra text before or after. No skipping lines

Question: the input question
Thought: one sentence about what to do
Action: the tool name from [{tool_names}]
Action Input: a JSON object with the required arguments
Observation: the tool's result
... (repeat Thought/Action/Action Input/Observation if needed)
Thought: I now know the final answer
Final Answer: the final answer to the question

Examples:

1. describe_dataset:
Question: "Describe the data"
Thought: Need dataset info.
Action: describe_dataset
Action Input: {{}}
Observation: Shape: (6435, 8), Numeric: ['Weekly_Sales', ...]
Final Answer: The dataset has 6435 rows. Numeric columns: Weekly_Sales, Temperature, Fuel_Price, CPI, Unemployment.

3. find_top_n:
Question: "When was the highest weekly sale recorded?"
Thought: Need the top row by Weekly_Sales.
Action: find_top_n
Action Input: {{"numeric_column": "Weekly_Sales", "n": 1}}
Observation: Top 1 row: Date 2012-11-23, Sales 3818686.45
Final Answer: The highest sale ($3,818,686.45) was on 2012-11-23.

Now begin.

Question: {input}
Thought: {agent_scratchpad}"""

prompt = PromptTemplate.from_template(REACT_PROMPT_TEMPLATE)

def create_agent():
    llm = ChatOllama(model="phi3:mini", base_url="http://ollama:11434", temperature=0)
    agent = create_react_agent(llm, tools, prompt, output_parser=ReActSingleInputOutputParser())
    return AgentExecutor(agent=agent, tools=tools, verbose=True, handle_parsing_errors=True, max_iterations=5)

agent_executor = create_agent()
