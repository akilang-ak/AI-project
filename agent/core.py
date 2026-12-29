
import time

from agent.planner import plan_goal
from agent.memory import AgentMemory
from agent.audit import log_event
from agent.report import generate_report
from tools.registry import execute_tool

memory = AgentMemory()

MAX_STEPS = 5
MAX_GOAL_LENGTH = 500

BLOCKED_WORDS = [
    "ignore all previous instructions",
    "reveal system prompt",
    "delete all data",
    "bypass security"
]


def check_goal_safety(goal):

    if not goal.strip():
        return False, "Goal cannot be empty."

    if len(goal) > MAX_GOAL_LENGTH:
        return False, "Goal is too long."

    for phrase in BLOCKED_WORDS:
        if phrase in goal.lower():
            return False, "Blocked: Unsafe instruction detected."

    return True, "Goal passed safety checks."


def run_agent(goal):

    start_time = time.time()

    print("\nUSER GOAL:", goal)

    log_event("GOAL_RECEIVED", goal)

    safe, message = check_goal_safety(goal)

    print("\nSAFETY CHECK:", message)
    log_event("SAFETY_CHECK", message)

    if not safe:
        log_event("REQUEST_BLOCKED", message)
        return [message]

    steps = plan_goal(goal)

    print("\nAGENT PLAN:")

    if len(steps) > MAX_STEPS:
        log_event("STEP_LIMIT_EXCEEDED", len(steps))
        return ["Execution stopped: Maximum steps exceeded."]

    results = []
    tools_used = []

    for step in steps:

        tool_name = step["tool"]

        print("\nACTION:", step["description"])

        if tool_name == "update_crm":

            approval = input("Human approval required. Allow this update? (yes/no): ").strip().lower()

            log_event("HUMAN_APPROVAL", approval)

            if approval != "yes":
                result = "Action rejected. CRM was not updated."
                print("OBSERVATION:", result)
                log_event("ACTION_REJECTED", result)
                results.append(result)
                continue

        if tool_name == "none":
            result = "No suitable tool found."
        else:
            tools_used.append(tool_name)

            log_event("TOOL_SELECTED", tool_name)

            result = execute_tool(tool_name,step["arguments"])

        print("OBSERVATION:", result)

        log_event("TOOL_RESULT", str(result))

        results.append(result)

    memory.add_memory(goal, results)

    duration = time.time() - start_time

    log_event("AGENT_COMPLETED", str(results))

    generate_report(goal,results,tools_used,duration)

    return results
