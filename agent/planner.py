
def plan_goal(goal):
    goal = goal.lower()
    steps = []

    if "sales" in goal:
        steps.append({
            "tool": "get_sales",
            "arguments": {"month": "March"},
            "description": "Get March sales data"
        })

    if "refund" in goal or "delivery" in goal or "password" in goal:
        steps.append({
            "tool": "search_kb",
            "arguments": {"query": goal},
            "description": "Search company knowledge base"
        })

    if "12%" in goal or "commission" in goal:
        steps.append({
            "tool": "calculate",
            "arguments": {"expression": "482000 * 0.12"},
            "description": "Calculate 12 percent commission"
        })

    if "update crm" in goal:
        steps.append({
            "tool": "update_crm",
            "arguments": {
                "customer_id": 12,
                "field": "city",
                "value": "Chennai"
            },
            "description": "Update customer CRM record"
        })

    if not steps:
        return [{
            "tool": "none",
            "arguments": {},
            "description": "No matching tool found"
        }]

    return steps
