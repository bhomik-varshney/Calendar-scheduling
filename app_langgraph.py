"""Streamlit app using LangGraph"""
import streamlit as st
import sys
import os

# Add parent directory to path
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, parent_dir)

from graph import calendar_graph
from state import CalendarState


# Page config
st.set_page_config(page_title="LangGraph Calendar Agent", layout="wide")
st.title("Google Calendar AI Agent")


# Initialize session state
if "messages" not in st.session_state:
    st.session_state.messages = []

if "thread_id" not in st.session_state:
    # Create a unique thread ID for this conversation session
    import uuid
    st.session_state.thread_id = str(uuid.uuid4())

# Display chat history
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

# Chat input
if prompt := st.chat_input("Ask me to manage your calendar..."):
    # Add user message to chat
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)
    
    # Prepare state
    initial_state: CalendarState = {
        "user_message": prompt,
        "original_message": None,
        "messages": st.session_state.messages.copy(),  # Pass conversation for context
        "intent": None,
        "action": None,
        "calendar_name": None,
        "calendar_id": None,
        "events": None,
        "available_calendars": None,
        "created_calendar": None,
        "created_events": None,
        "response": None,
        "error": None,
        "debug_matching": None,
        "next_step": None
    }
    
    # Configuration for thread-based memory
    config = {
        "configurable": {
            "thread_id": st.session_state.thread_id
        }
    }
    
    # Run graph
    with st.chat_message("assistant"):
        with st.spinner("Processing..."):
            try:
                # Execute graph with memory
                result = calendar_graph.invoke(initial_state, config)
                
                response = result.get("response", "I couldn't process that request.")
                
                # Display response
                st.markdown(response)
                
                # Show debug info in expander
                with st.expander("🔍 Debug Info"):
                    debug_info = {
                        "original_message": result.get("original_message"),
                        "reformatted_message": result.get("user_message"),
                        "intent": result.get("intent"),
                        "action": result.get("action"),
                        "calendar_name": result.get("calendar_name"),
                        "calendar_id": result.get("calendar_id"),
                        "events_count": len(result.get("events", [])),
                        "error": result.get("error")
                    }
                    
                    # Show calendar matching debug info
                    if result.get("debug_matching"):
                        debug_info["calendar_matching"] = result.get("debug_matching")
                    
                    # Show available calendars if any
                    if result.get("available_calendars"):
                        debug_info["available_calendars"] = [
                            {
                                "name": cal.get("name", cal.get("summary", "Unknown")), 
                                "id": cal.get("id", "")[:40] + "...",
                                "accessRole": cal.get("accessRole", "unknown"),
                                "primary": cal.get("primary", False)
                            } 
                            for cal in result.get("available_calendars", [])[:10]
                        ]
                    
                    st.json(debug_info)
                
                # Add assistant response to chat
                st.session_state.messages.append({"role": "assistant", "content": response})
                
            except Exception as e:
                error_msg = f"⚠️ Error: {str(e)}"
                st.error(error_msg)
                st.session_state.messages.append({"role": "assistant", "content": error_msg})

# Sidebar
with st.sidebar:
    st.header("ℹ️ About")
    st.caption(f"Session ID: {st.session_state.thread_id[:8]}...")
    
    if st.button("Clear Chat & Start New Session"):
        st.session_state.messages = []
        # Create new thread ID for fresh conversation
        import uuid
        st.session_state.thread_id = str(uuid.uuid4())
        st.rerun()
