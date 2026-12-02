"""LangGraph workflow definitions for the Plate Coach agent.

Five compiled graphs share the node module (agent.nodes):

- build_analysis_graph(): the main photo flow
      vision_intake -> input_gate -(gate)-> nutrition_analysis -> scoring
      -> improvement_planner -> goal_adjuster -> suggestion_critic (LLM reviewer)
      -> evaluator -(retry once)-> improvement_planner
                   -(ok)-> propose_save -> hitl_gate
  input_gate stops at END on a low-confidence photo; hitl_gate interrupts for [Y/N]
  before saving the meal to the local history file.
- build_question_graph(): RAG Q&A, with a web search for foods the database lacks
      scope_guard -(in scope)-> nutrition_retrieval -(unknown food)-> web_search -> nutrition_qa
                                                    -(all known)-> nutrition_qa
- build_simulation_graph(): what-if
      scope_guard -(in scope)-> simulation_handler -(unknown added food)-> web_search -> simulation_compute
                                                   -(known)-> simulation_compute
                                                   -(unparseable / not in meal)-> END
- build_history_graph(): history_analyzer   (trend over up to 20 photos)
- build_export_graph(): hitl_gate   (export the conversation summary, after [Y/N])

The analysis and export graphs are compiled with a checkpointer, which
interrupt() needs to pause and resume across the CLI's [Y/N] prompt.
"""

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

from agent.nodes import (
    evaluator_node,
    goal_adjuster_node,
    history_analyzer_node,
    hitl_gate_node,
    improvement_planner_node,
    input_gate_node,
    nutrition_analysis_node,
    nutrition_qa_node,
    nutrition_retrieval_node,
    scope_guard_node,
    scoring_node,
    simulation_compute_node,
    simulation_handler_node,
    suggestion_critic_node,
    vision_intake_node,
    web_search_node,
)
from agent.state import PlateCoachState
from agent.tools import HISTORY_PATH

MAX_EVALUATOR_RETRIES = 1


def propose_save_node(state: PlateCoachState) -> dict:
    """Stage the "save this meal to history" write for the HITL gate.

    Only stages it -- the write itself happens in hitl_gate, after a yes.
    """
    if not state.get("save_history"):
        return {}
    out = state.get("final_output") or {}
    entry = {
        "image_path": state.get("image_path"),
        "food": out.get("food"),
        "healthy_score": (out.get("healthy_score") or {}).get("score"),
        "goal": state.get("goal"),
    }
    return {
        "pending_write": {
            "target": str(HISTORY_PATH),
            "mode": "append_json",
            "content": entry,
            "description": f"save this meal ({entry['food']}, score {entry['healthy_score']}) to your meal history",
        }
    }


def _route_scope(next_node: str):
    def route(state: PlateCoachState) -> str:
        return next_node if state.get("in_scope") else END

    return route


def _route_gate(state: PlateCoachState) -> str:
    return "nutrition_analysis" if state.get("gate_ok") else END


def _route_evaluator(state: PlateCoachState) -> str:
    return "propose_save" if state.get("evaluator_ok") else "improvement_planner"


def build_analysis_graph(checkpointer=None):
    """The main photo-analysis flow (see module docstring)."""
    graph = StateGraph(PlateCoachState)

    graph.add_node("vision_intake", vision_intake_node)
    graph.add_node("input_gate", input_gate_node)
    graph.add_node("nutrition_analysis", nutrition_analysis_node)
    graph.add_node("scoring", scoring_node)
    graph.add_node("improvement_planner", improvement_planner_node)
    graph.add_node("goal_adjuster", goal_adjuster_node)
    graph.add_node("suggestion_critic", suggestion_critic_node)
    graph.add_node("evaluator", evaluator_node)
    graph.add_node("propose_save", propose_save_node)
    graph.add_node("hitl_gate", hitl_gate_node)

    graph.add_edge(START, "vision_intake")
    graph.add_edge("vision_intake", "input_gate")
    graph.add_conditional_edges("input_gate", _route_gate, {"nutrition_analysis": "nutrition_analysis", END: END})
    graph.add_edge("nutrition_analysis", "scoring")
    graph.add_edge("scoring", "improvement_planner")
    graph.add_edge("improvement_planner", "goal_adjuster")
    graph.add_edge("goal_adjuster", "suggestion_critic")
    graph.add_edge("suggestion_critic", "evaluator")
    graph.add_conditional_edges(
        "evaluator",
        _route_evaluator,
        {"propose_save": "propose_save", "improvement_planner": "improvement_planner"},
    )
    graph.add_edge("propose_save", "hitl_gate")
    graph.add_edge("hitl_gate", END)

    return graph.compile(checkpointer=checkpointer or InMemorySaver())


def _route_retrieval(state: PlateCoachState) -> str:
    return "web_search" if state.get("web_search_targets") else "nutrition_qa"


def _route_simulation(state: PlateCoachState) -> str:
    if state.get("error") or not state.get("simulation_change"):
        return END
    return "web_search" if state.get("web_search_targets") else "simulation_compute"


def build_question_graph():
    """Free-text nutrition question: scope guard, retrieval (database, then the
    web for foods it lacks), then the grounded answer."""
    graph = StateGraph(PlateCoachState)
    graph.add_node("scope_guard", scope_guard_node)
    graph.add_node("nutrition_retrieval", nutrition_retrieval_node)
    graph.add_node("web_search", web_search_node)
    graph.add_node("nutrition_qa", nutrition_qa_node)
    graph.add_edge(START, "scope_guard")
    graph.add_conditional_edges(
        "scope_guard", _route_scope("nutrition_retrieval"), {"nutrition_retrieval": "nutrition_retrieval", END: END}
    )
    graph.add_conditional_edges(
        "nutrition_retrieval", _route_retrieval, {"web_search": "web_search", "nutrition_qa": "nutrition_qa"}
    )
    graph.add_edge("web_search", "nutrition_qa")
    graph.add_edge("nutrition_qa", END)
    return graph.compile()


def build_simulation_graph():
    """What-if question against the last analyzed meal: scope guard, parse,
    web search for an added food the database lacks, then Code-Exec numbers."""
    graph = StateGraph(PlateCoachState)
    graph.add_node("scope_guard", scope_guard_node)
    graph.add_node("simulation_handler", simulation_handler_node)
    graph.add_node("web_search", web_search_node)
    graph.add_node("simulation_compute", simulation_compute_node)
    graph.add_edge(START, "scope_guard")
    graph.add_conditional_edges(
        "scope_guard", _route_scope("simulation_handler"), {"simulation_handler": "simulation_handler", END: END}
    )
    graph.add_conditional_edges(
        "simulation_handler",
        _route_simulation,
        {"web_search": "web_search", "simulation_compute": "simulation_compute", END: END},
    )
    graph.add_edge("web_search", "simulation_compute")
    graph.add_edge("simulation_compute", END)
    return graph.compile()


def build_history_graph():
    """Single-node graph for the up-to-20-photo weekly trend analysis command."""
    graph = StateGraph(PlateCoachState)
    graph.add_node("history_analyzer", history_analyzer_node)
    graph.add_edge(START, "history_analyzer")
    graph.add_edge("history_analyzer", END)
    return graph.compile()


def build_export_graph(checkpointer=None):
    """Export the conversation summary: the HITL gate asks before the file is written."""
    graph = StateGraph(PlateCoachState)
    graph.add_node("hitl_gate", hitl_gate_node)
    graph.add_edge(START, "hitl_gate")
    graph.add_edge("hitl_gate", END)
    return graph.compile(checkpointer=checkpointer or InMemorySaver())
