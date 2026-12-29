
def get_sales(month):
    sales_data = {
        "January": 325000,
        "February": 410000,
        "March": 482000,
        "April": 390000
    }
    return sales_data.get(month, "Sales data not found")


def search_kb(query):
    query = query.lower()

    if "refund" in query:
        return "Refunds are available within 7 days of purchase."

    elif "delivery" in query:
        return "Standard delivery takes 3 to 5 business days."

    elif "password" in query or "account" in query:
        return "Customers should use the password reset option."

    return "No matching knowledge found."


def calculate(expression):
    allowed = {
        "482000 * 0.12": 57840,
        "482000 * 0.10": 48200,
        "482000 + 50000": 532000
    }
    return allowed.get(expression, "Calculation not supported")


def draft_email(to, subject, body):
    return {
        "status": "draft_created",
        "to": to,
        "subject": subject,
        "body": body
    }


def update_crm(customer_id, field, value):
    return {
        "status": "updated",
        "customer_id": customer_id,
        "field": field,
        "new_value": value
    }

TOOL_REGISTRY = {
    "get_sales": get_sales,
    "search_kb": search_kb,
    "calculate": calculate,
    "draft_email": draft_email,
    "update_crm": update_crm
}


def execute_tool(tool_name, arguments):

    if tool_name not in TOOL_REGISTRY:
        return "Error: Tool not found"

    try:
        return TOOL_REGISTRY[tool_name](**arguments)

    except TypeError as error:
        return f"Invalid tool arguments: {error}"

    except Exception as error:
        return f"Tool execution failed: {error}"
