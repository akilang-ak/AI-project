
class AgentMemory:

    def __init__(self):
        self.history = []

    def add_memory(self, goal, result):
        self.history.append({
            "goal": goal,
            "result": result
        })

    def show_memory(self):
        return self.history

    def clear_memory(self):
        self.history = []
