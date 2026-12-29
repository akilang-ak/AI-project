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

    if "delivery" in query:
        return "Standard delivery takes 3 to 5 business days."

    if "password" in query or "account" in query:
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


TOOL_REGISTRY = {
    "get_sales": get_sales,
    "search_kb": search_kb,
    "calculate": calculate,
    "draft_email": draft_email
}


def execute_tool(tool_name, arguments):

    if tool_name not in TOOL_REGISTRY:
        return "Error: Tool not found"

    try:
        tool = TOOL_REGISTRY[tool_name]
        return tool(**arguments)

    except TypeError as error:
        return f"Invalid tool arguments: {error}"

    except Exception as error:
        return f"Tool execution failed: {error}"