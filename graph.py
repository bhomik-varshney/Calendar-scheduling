"""LangGraph workflow definition"""
from langgraph.graph import StateGraph, START, END
from langgraph.checkpoint.memory import MemorySaver
from state import CalendarState
from nodes import (
    preprocess_user_message_node,
    router_node,
    parse_calendar_request_node,
    execute_calendar_workflow_node,
    format_response_node,
    general_response_node,
    error_node
)


def route_after_preprocess(state: CalendarState) -> str:
    """Conditional edge: route after preprocessing"""
    return state.get("next_step", "router")


def route_after_router(state: CalendarState) -> str:
    """Conditional edge: route based on intent classification"""
    next_step = state.get("next_step", "end")
    if next_step == "end":
        return END
    return next_step


def route_after_parse(state: CalendarState) -> str:
    """Conditional edge: route after parsing"""
    if state.get("error"):
        return "error"
    return state.get("next_step", END)


def route_after_execution(state: CalendarState) -> str:
    """Conditional edge: route after workflow execution"""
    if state.get("error"):
        return "error"
    return state.get("next_step", END)


def route_to_end(state: CalendarState) -> str:
    """Always route to END"""
    return END


def create_calendar_graph() -> StateGraph:
    """Build the LangGraph StateGraph"""
    
    # Initialize graph with typed state
    graph = StateGraph(CalendarState)
    
    # Add nodes
    graph.add_node("preprocess", preprocess_user_message_node)
    graph.add_node("router", router_node)
    graph.add_node("parse_calendar_request", parse_calendar_request_node)
    graph.add_node("execute_calendar_workflow", execute_calendar_workflow_node)
    graph.add_node("format_response", format_response_node)
    graph.add_node("general_response", general_response_node)
    graph.add_node("error", error_node)
    
    # Define edges
    # Start -> Preprocess
    graph.add_edge(START, "preprocess")
    
    # Preprocess -> Router
    graph.add_conditional_edges(
        "preprocess",
        route_after_preprocess,
        {
            "router": "router"
        }
    )
    
    # Router -> Parse Calendar | General Response
    graph.add_conditional_edges(
        "router",
        route_after_router,
        {
            "parse_calendar_request": "parse_calendar_request",
            "general_response": "general_response",
            END: END
        }
    )
    
    # Parse -> Execute | Error
    graph.add_conditional_edges(
        "parse_calendar_request",
        route_after_parse,
        {
            "execute_calendar_workflow": "execute_calendar_workflow",
            "error": "error",
            END: END
        }
    )
    
    # Execute -> Format Response | Error
    graph.add_conditional_edges(
        "execute_calendar_workflow",
        route_after_execution,
        {
            "format_response": "format_response",
            "error": "error",
            END: END
        }
    )
    
    # Format Response -> END
    graph.add_edge("format_response", END)
    
    # General Response -> END
    graph.add_edge("general_response", END)
    
    # Error -> END
    graph.add_edge("error", END)
    
    # Add memory saver for conversation history
    memory = MemorySaver()
    
    return graph.compile(checkpointer=memory)


# Create the compiled graph with memory
calendar_graph = create_calendar_graph()
