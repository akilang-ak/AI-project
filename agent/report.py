
import json
import os
from datetime import datetime


def generate_report(goal, results, tools_used, duration):

    os.makedirs("outputs/agent", exist_ok=True)

    report = {
        "goal": goal,
        "status": "completed",
        "total_steps": len(results),
        "tools_used": tools_used,
        "results": [str(result) for result in results],
        "execution_time_seconds": round(duration, 3),
        "created_at": datetime.now().isoformat(timespec="seconds")
    }

    filename = "outputs/agent/execution_report.json"

    with open(filename, "w", encoding="utf-8") as file:
        json.dump(report, file, indent=4)

    print("\nEXECUTION REPORT SAVED:", filename)

    return report
