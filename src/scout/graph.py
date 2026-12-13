"""Graph assembly. Read this file top to bottom to see the whole agent."""
from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from . import nodes as n
from .state import ScoutState


def build_graph(checkpointer=None):
    g = StateGraph(ScoutState)
    for name, fn in [("intake", n.intake), ("assess_request", n.assess_request), ("clarify", n.clarify),
                     ("plan_search", n.plan_search), ("review_plan", n.review_plan), ("fetch", n.fetch),
                     ("broaden", n.broaden), ("prepare", n.prepare), ("analyse_batch", n.analyse_batch),
                     ("aggregate", n.aggregate), ("write_brief", n.write_brief),
                     ("no_data", n.no_data), ("finalize", n.finalize)]:
        g.add_node(name, fn)

    g.add_edge(START, "intake")
    g.add_edge("intake", "assess_request")
    g.add_conditional_edges("assess_request", n.route_after_assess,
                            {"clarify": "clarify", "plan": "plan_search"})        # decision 1
    g.add_edge("clarify", "assess_request")                                       # re-check with answers
    g.add_conditional_edges("plan_search", n.route_after_plan,
                            {"review": "review_plan", "fetch": "fetch"})
    g.add_conditional_edges("review_plan", n.route_after_review,
                            {"fetch": "fetch", "replan": "plan_search"})
    g.add_conditional_edges("fetch", n.route_after_fetch,                         # decision 2
                            {"broaden": "broaden", "analyse": "prepare", "no_data": "no_data"})
    g.add_edge("broaden", "fetch")
    g.add_conditional_edges("prepare", n.fan_out, ["analyse_batch"])              # Send API map step
    g.add_edge("analyse_batch", "aggregate")                                      # join
    g.add_conditional_edges("aggregate", n.route_after_aggregate,
                            {"write": "write_brief", "no_data": "no_data"})
    g.add_edge("write_brief", "finalize")
    g.add_edge("no_data", "finalize")
    g.add_edge("finalize", END)
    return g.compile(checkpointer=checkpointer or MemorySaver())
