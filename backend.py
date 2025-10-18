# Phase 2: Setup Backend (With FastAPI)
#1. Setup Pydantic model
from pydantic import BaseModel
from typing import List
# Front end knows, what kind of data to send, Backend knows what kind of data to receive. 

class RequestState(BaseModel):
    model_name: str
    model_provider:str
    system_prompt:str
    messages: List[str]
    allow_search:bool


#2. Setup AI Agent from frontEnd request
from fastapi import FastAPI
from ai_agent import get_response_from_ai_agent
ALLOWED_MODEL_NAMES=[
    "llama3-70b-8192","mixtral-8x7b-32768",
    "llama-3.3-70b-versatile","gpt-4o-mini"
]
app= FastAPI(title="AI Agent")
@app.post("/chat")
def chat_endpoint(request:RequestState):
    """
    API endpoint to interact with the chatbot using langgraph and search tools. 
    It dynamically selects the model specified in the request.
    """
    if request.model_name not in ALLOWED_MODEL_NAMES:
        return {"error": "Invalid Model name. Kindly select a valid model name"}
    llm_id= request.model_name
    provider=request.model_provider
    allow_search=request.allow_search
    system_prompt=request.system_prompt
    query=request.messages
    
    #Create AI Agent and get response from it 
    response=get_response_from_ai_agent(llm_id,query,allow_search,system_prompt,provider)
    return response
#3. Run app and explore swagger UI docs
if __name__=="__main__":
    import uvicorn
    uvicorn.run(app, host="127.0.0.1", port=9999)
    