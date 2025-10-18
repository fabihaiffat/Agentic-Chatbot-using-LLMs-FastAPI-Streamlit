# Step 1. Set up API Keys for GROQ, openAI and Tavily
import os
from dotenv import load_dotenv
load_dotenv() 

GROQ_API_KEY= os.environ.get("GROQ_API_KEY")
TAVILY_API_KEY= os.environ.get ("TAVILY_API_KEY")
OPENAI_API_KEY= os.environ.get ("OPENAI_API_KEY")

# Step 2. Set up LLM & Tools

from langchain_groq import ChatGroq
from langchain_openai import ChatOpenAI
from langchain_tavily import TavilySearch
from langchain_core.messages import SystemMessage, HumanMessage

#LLM & tool setup
openai_llm= ChatOpenAI(model="gpt-4o-mini")                 
groq_llm=ChatGroq(model="llama-3.3-70b-versatile")              
search_tool = TavilySearch(max_results=2)

# Step 3. Set up AI Agent with search tool functionality

from langchain.agents import create_agent
from langchain_core.messages.ai import AIMessage

def get_response_from_ai_agent(llm_id,query,allow_search,system_prompt,provider):
    if provider=="Groq":
        llm=ChatGroq(model=llm_id)
    elif provider=="OpenAI":
        llm= ChatOpenAI(model=llm_id)

    tools=[TavilySearch(max_results=2)] if allow_search else []

    agent=create_agent(
        model=groq_llm,
        tools=tools)

    #system_prompt = "Act as an AI chatbot who is smart and friendly"
    # state = {
    #     "messages": [
    #         SystemMessage(content=system_prompt),
    #         HumanMessage(content=query)
    #     ]}
    state = {
    "messages": [
        SystemMessage(content=system_prompt),
        HumanMessage(content="\n".join(query))
    ]}

    response=agent.invoke(state)
    messages=response.get("messages")
    ai_messages=[message.content for message in messages if isinstance(message,AIMessage)]
    return (ai_messages[-1])
