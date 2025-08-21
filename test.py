from app.supervisor.agent_supervisor import AgentSupervisor

agent = AgentSupervisor().agent_supervisor()

from IPython.display import display, Image

display(Image(agent.get_graph().draw_mermaid_png()))
