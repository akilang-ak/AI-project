
import json
import os
from datetime import datetime

AUDIT_FILE = "outputs/agent/audit_log.json"


def log_event(event, details):

    os.makedirs("outputs/agent", exist_ok=True)

    record = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "event": event,
        "details": details
    }

    if os.path.exists(AUDIT_FILE):
        with open(AUDIT_FILE, "r", encoding="utf-8") as file:
            try:
                logs = json.load(file)
            except json.JSONDecodeError:
                logs = []
    else:
        logs = []

    logs.append(record)

    with open(AUDIT_FILE, "w", encoding="utf-8") as file:
        json.dump(logs, file, indent=4)

    print("AUDIT:", event)
