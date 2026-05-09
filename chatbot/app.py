from langchain_openai import AzureChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.callbacks import BaseCallbackHandler

import streamlit as st
import os
from dotenv import load_dotenv

load_dotenv()

## LangSmith tracing (auto-configured via env vars)
## LANGSMITH_TRACING=true, LANGSMITH_API_KEY, LANGSMITH_PROJECT in .env


# Cost tracking callback for Azure OpenAI GPT-4o-mini
class CostTracker(BaseCallbackHandler):
    # Azure GPT-4o-mini pricing (per token)
    INPUT_COST_PER_TOKEN = 0.00000015   # $0.15 per 1M input tokens
    OUTPUT_COST_PER_TOKEN = 0.0000006   # $0.60 per 1M output tokens

    def __init__(self):
        self.prompt_tokens = 0
        self.completion_tokens = 0
        self.total_tokens = 0
        self.cost = 0.0

    def on_llm_end(self, response, **kwargs):
        usage = response.llm_output.get("token_usage", {})
        self.prompt_tokens = usage.get("prompt_tokens", 0)
        self.completion_tokens = usage.get("completion_tokens", 0)
        self.total_tokens = usage.get("total_tokens", 0)
        input_cost = self.prompt_tokens * self.INPUT_COST_PER_TOKEN
        output_cost = self.completion_tokens * self.OUTPUT_COST_PER_TOKEN
        self.cost = input_cost + output_cost


## Prompt Template
prompt = ChatPromptTemplate.from_messages(
    [
        ("system", "You are a helpful assistant. Please response to the user queries"),
        ("user", "Question:{question}")
    ]
)

## streamlit framework
st.title('Langchain Demo With Azure OpenAI API')
input_text = st.text_input("Search the topic u want")

# Azure OpenAI LLM
llm = AzureChatOpenAI(
    azure_deployment=os.getenv("AZURE_OPENAI_DEPLOYMENT"),
    azure_endpoint=os.getenv("AZURE_OPENAI_ENDPOINT"),
    api_key=os.getenv("AZURE_OPENAI_API_KEY"),
    api_version=os.getenv("AZURE_OPENAI_API_VERSION"),
)
output_parser = StrOutputParser()
chain = prompt | llm | output_parser

if input_text:
    cost_tracker = CostTracker()
    result = chain.invoke({'question': input_text}, config={"callbacks": [cost_tracker]})
    st.write(result)

    # Display cost metrics
    st.divider()
    col1, col2, col3, col4 = st.columns(4)
    col1.metric("Input Tokens", cost_tracker.prompt_tokens)
    col2.metric("Output Tokens", cost_tracker.completion_tokens)
    col3.metric("Total Tokens", cost_tracker.total_tokens)
    col4.metric("Est. Cost", f"${cost_tracker.cost:.6f}")
