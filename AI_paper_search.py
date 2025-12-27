from openai import OpenAI
import os
import json
from pubmed import search_pubmed

# Load API key from environment variable
client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))

tools = [
    {
        "type": "function",
        "name": "search_pubmed",
        "description": "Search PubMed for academic publications",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "Search keywords"}
            },
            "required": ["query"]
        }
    }
]

# Search for papers
# 1. Create a running input list
TR = "IRF8"
cell_type = "Microglia"
input_list = [
    {"role": "user", "content": "Search PubMed to find papers published since 2015 about " +
        TR + " in " + cell_type + " differentiation or homeostasis. Consider key words in title, abstract and text word."}
]

# 2. Prompt the model with tools defined
response = client.responses.create(
    model="gpt-5",
    input=input_list,
    instructions="Call tool search_pubmed to search for papers",
    tools=tools
)

# Save function call outputs for subsequent requests
function_call = []
function_call_arguments = []
input_list += response.output

for item in response.output:
    if item.type == "function_call":
        function_call.append(item)
        function_call_arguments.append(json.loads(item.arguments))

# 3. Execute the function logic request by the model
tool_results = []
for tc in function_call:
    function_call_arguments = json.loads(tc.arguments)
    print(tc.call_id)
    result = {"pubmed_result": search_pubmed(function_call_arguments["query"])}
    tool_results.append({
        "type": "function_call_output",
        "call_id": tc.call_id,
        "output": json.dumps(result),
    })

# 4. Provide function call results to the model
input_list += tool_results

response = client.responses.create(
    model="gpt-5-mini",
    input=input_list,
    instructions="After receiving tool results, list the paper names with PMID, do not make extra comments."
)

print(response.output_text)

print(response.model_dump_json(indent=2))
