"""Typed state definition for LangGraph calendar agent"""
from typing import TypedDict, List, Optional, Literal, Annotated
from datetime import datetime
from langgraph.graph import add_messages


class CalendarState(TypedDict):
    """State object that flows through the graph"""
    
    # User input
    user_message: str
    original_message: Optional[str]  # Original user message before preprocessing
    messages: Annotated[List[dict], add_messages]  # Built-in message accumulation
    
    # Intent classification
    intent: Optional[Literal["calendar", "general", "unknown"]]
    
    # Parsed calendar request details
    action: Optional[Literal["list_calendars", "create_calendar", "list_events", "create_event"]]
    calendar_name: Optional[str]
    calendar_id: Optional[str]
    
    # Event details (for create_event action)
    events: Optional[List[dict]]  # List of {summary, start_datetime, end_datetime, location, description}
    
    # Execution results
    available_calendars: Optional[List[dict]]
    created_calendar: Optional[dict]
    created_events: Optional[List[dict]]
    
    # Response
    response: Optional[str]
    error: Optional[str]
    
    # Debug info
    debug_matching: Optional[dict]
    
    # Control flow
    next_step: Optional[str]
