
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from agent.core import run_agent
from tools.registry import execute_tool

app = FastAPI(title="Enterprise AI Agent API")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"]
)

pending_actions = {}


class AgentRequest(BaseModel):
    goal: str


class ApprovalRequest(BaseModel):
    action_id: str
    decision: str


@app.get("/")
def home():
    return {"message": "Enterprise AI Agent API is running"}


@app.post("/agent/run")
def run_agent_api(request: AgentRequest):
    goal = request.goal.lower()

    if "update crm" in goal:
        action_id = "crm_001"

        pending_actions[action_id] = {
            "tool": "update_crm",
            "arguments": {
                "customer_id": 12,
                "field": "city",
                "value": "Chennai"
            },
            "status": "pending"
        }

        return {
            "status": "pending_approval",
            "message": "Human approval required.",
            "action_id": action_id,
            "action": pending_actions[action_id]
        }

    try:
        results = run_agent(request.goal)
        return {
            "status": "success",
            "goal": request.goal,
            "results": results
        }
    except Exception as error:
        return {
            "status": "error",
            "message": str(error)
        }


@app.post("/agent/approval")
def approve_action(request: ApprovalRequest):
    action = pending_actions.get(request.action_id)

    if not action:
        return {"status": "error", "message": "Action not found"}

    if action["status"] != "pending":
        return {"status": "error", "message": "Action already processed"}

    if request.decision.lower() == "approve":
        result = execute_tool(
            action["tool"],
            action["arguments"]
        )
        action["status"] = "approved"

        return {
            "status": "success",
            "message": "CRM update approved and executed.",
            "result": result
        }

    elif request.decision.lower() == "reject":
        action["status"] = "rejected"

        return {
            "status": "rejected",
            "message": "CRM update rejected. No update executed."
        }

    return {
        "status": "error",
        "message": "Decision must be approve or reject."
    }
