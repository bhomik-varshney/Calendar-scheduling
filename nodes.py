"""Graph nodes for LangGraph calendar agent"""
from groq import Groq
import os
import json
import re
from datetime import datetime, timedelta
from typing import Dict
from state import CalendarState
import sys
import os

# Add parent directory to path to import calendar_tools
parent_dir = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, parent_dir)

from calendar_tools import (
    list_calendar_list, 
    create_calendar_list, 
    list_calendar_events, 
    insert_calendar_event
)


# Initialize Groq client
GROQ_API_KEY = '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'
client = Groq(api_key=GROQ_API_KEY)
MODEL = 'llama-3.3-70b-versatile'  # Smaller model for efficiency


def preprocess_user_message_node(state: CalendarState) -> CalendarState:
    """
    Preprocessing agent that reads user message and reformats it into 
    a clear, structured format for the main agent to process.
    """
    
    user_msg = state["user_message"]
    messages = state.get("messages", [])
    
    # Get current date and time dynamically
    now = datetime.now()
    today = now.strftime("%A, %B %d, %Y")  # e.g., "Monday, December 23, 2025"
    current_time = now.strftime("%I:%M %p")  # e.g., "02:30 PM"
    tomorrow = (now + timedelta(days=1)).strftime("%A, %B %d, %Y")
    next_week = (now + timedelta(days=7)).strftime("%A, %B %d, %Y")
    
    # Calculate relative dates for examples
    tomorrow_date = (now + timedelta(days=1)).strftime("%B %d, %Y")
    
    # Build context from recent messages
    context_str = ""
    if messages and len(messages) > 0:
        recent = messages[-4:]  # Last 2 exchanges
        context_str = "\n\nRECENT CONTEXT (use this to resolve references like 'it', 'that calendar'):\n"
        for msg in recent:
            # Handle both dict and Message objects
            if isinstance(msg, dict):
                role = msg.get("role", "").upper()
                content = msg.get("content", "")[:150]
            else:
                # LangGraph Message object
                role = msg.type.upper() if hasattr(msg, 'type') else "USER"
                content = str(msg.content)[:150] if hasattr(msg, 'content') else ""
            context_str += f"{role}: {content}\n"
    
    prompt = f"""You are a message preprocessing agent. Your job is to read the user's message and rewrite it in a clear, structured format that will help the calendar agent understand exactly what to do.

CURRENT DATE AND TIME CONTEXT:
- Today: {today}
- Current Time: {current_time}
- Tomorrow: {tomorrow}
- Next Week: {next_week}
{context_str}
User's current message:
"{user_msg}"

Your task:
1. USE RECENT CONTEXT to resolve references (like "it", "that", "there", "my calendar")
2. Identify the user's intent (list calendars, create calendar, add event, show events, or general question)
3. Extract key information: calendar names, event details, dates, times, locations
4. Rewrite the message in a clear, structured format with ACCURATE dates and times
5. Preserve all important details from the original message
6. Use explicit language like "create", "add", "show", "list"
7. Make calendar names and event titles clear and unambiguous
8. ALWAYS convert relative dates (today, tomorrow, next week) to actual dates using the context above

Examples:

Input: "hey can u add smth to dwarka plan like temple visit on 2nd jan at 11"
Output: "Add an event to the calendar named 'dwarka plan'. Event title: 'temple visit'. Date: January 2, 2026. Time: 11:00 AM."

Input (after discussing "wedding stuff"): "add event to it"
Output: "Add an event to the calendar named 'wedding stuff'."

Input: "show me what i have coming up"
Output: "Show my upcoming events from all calendars."

CRITICAL RULES:
- USE RECENT CONTEXT to identify calendar names from previous messages
- When user says "tomorrow", use: {tomorrow_date}
- When user says "today", use: {today}
- Preserve exact calendar names mentioned by the user
- Make the action clear (create, add, show, list)

Return ONLY the reformatted message, nothing else."""

    try:
        response = client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.3,
            max_tokens=300
        )
        
        reformatted_message = response.choices[0].message.content.strip()
        
        # Remove quotes if the LLM wrapped the response in quotes
        if reformatted_message.startswith('"') and reformatted_message.endswith('"'):
            reformatted_message = reformatted_message[1:-1]
        
        # Store original message and update with reformatted version
        state["original_message"] = user_msg
        state["user_message"] = reformatted_message
        state["next_step"] = "router"
        
    except Exception as e:
        # If preprocessing fails, continue with original message
        state["original_message"] = user_msg
        state["next_step"] = "router"
    
    return state


def router_node(state: CalendarState) -> CalendarState:
    """Classify user intent - calendar vs general conversation"""
    user_msg = state["user_message"].lower()
    
    # Simple keyword-based classification (deterministic, no LLM)
    calendar_keywords = [
        "calendar", "event", "schedule", "meeting", "appointment",
        "add", "create", "list", "show", "delete", "update",
        "tomorrow", "today", "next week", "remind", "upcoming", "future"
    ]
    
    is_calendar_intent = any(keyword in user_msg for keyword in calendar_keywords)
    
    if is_calendar_intent:
        state["intent"] = "calendar"
        state["next_step"] = "parse_calendar_request"
    else:
        state["intent"] = "general"
        state["next_step"] = "general_response"
    
    return state


def parse_calendar_request_node(state: CalendarState) -> CalendarState:
    """Use LLM to parse calendar request into structured data"""
    
    messages = state.get("messages", [])
    
    # Build minimal context
    context_str = ""
    if messages and len(messages) > 0:
        recent = messages[-2:]  # Just last exchange
        context_str = "\n\nRECENT CONTEXT:\n"
        for msg in recent:
            # Handle both dict and Message objects
            if isinstance(msg, dict):
                role = msg.get("role", "").upper()
                content = msg.get("content", "")[:100]
            else:
                role = msg.type.upper() if hasattr(msg, 'type') else "USER"
                content = str(msg.content)[:100] if hasattr(msg, 'content') else ""
            context_str += f"{role}: {content}\n"
    
    prompt = f"""Extract calendar action details from user request. Today is December 23, 2025.
{context_str}
Current user request: "{state['user_message']}"

Parse and return JSON with this structure:
{{
    "action": "list_calendars|create_calendar|list_events|create_event",
    "calendar_name": "calendar name if mentioned or null",
    "events": [
        {{
            "summary": "event title",
            "start_datetime": "2025-12-24T10:00:00",
            "end_datetime": "2025-12-24T11:00:00",
            "location": "location or empty",
            "description": "description or empty",
            "timezone": "Asia/Kolkata"
        }}
    ]
}}

Action detection rules:
- "list my calendars" → action: "list_calendars"
- "create calendar X" → action: "create_calendar", calendar_name: X
- "show my events" or "upcoming events" or "what's scheduled" → action: "list_events"
- "add event" or "create event" or "schedule" → action: "create_event"

IMPORTANT Rules for calendar_name:
- USE CONTEXT to identify calendar names if user refers to previous discussion
- If user says "to my calendar named as X" or "to X calendar" → extract X as calendar_name
- If user says "add to dwarka plan" or "in dwarka plan" → extract "dwarka plan" as calendar_name
- If user says "create event in X" → extract X as calendar_name
- Only set calendar_name to null if NO calendar is mentioned
- EXTRACT the exact calendar name mentioned by the user

Other Rules:
- Convert all dates to ISO format YYYY-MM-DDTHH:MM:SS
- Convert 12-hour to 24-hour time (3pm = 15:00:00, 11 am = 11:00:00)
- If no end time, add 1 hour to start
- Default timezone: Asia/Kolkata
- For multiple events, include all in events array
- The event summary should be the event description, NOT the calendar name

Examples:
Input: "add event to my calendar named as 'dwarka plan' to visit temple"
Output: {{"action": "create_event", "calendar_name": "dwarka plan", "events": [{{"summary": "visit temple", ...}}]}}

Input: "show my upcoming events" or "what's on my calendar"
Output: {{"action": "list_events", "calendar_name": null, "events": []}}

Input: "show events from dwarka plan calendar"
Output: {{"action": "list_events", "calendar_name": "dwarka plan", "events": []}}

Input: "add meeting tomorrow at 3pm"
Output: {{"action": "create_event", "calendar_name": null, "events": [{{"summary": "meeting", ...}}]}}

Return ONLY valid JSON, no explanation."""

    try:
        response = client.chat.completions.create(
            model=MODEL,
            messages=[{"role": "user", "content": prompt}],
            temperature=0.1,
            max_tokens=1000
        )
        
        content = response.choices[0].message.content.strip()
        
        # Extract JSON from response (handle markdown code blocks)
        if "```json" in content:
            content = content.split("```json")[1].split("```")[0].strip()
        elif "```" in content:
            content = content.split("```")[1].split("```")[0].strip()
        
        parsed = json.loads(content)
        
        state["action"] = parsed.get("action")
        state["calendar_name"] = parsed.get("calendar_name")
        state["events"] = parsed.get("events", [])
        state["next_step"] = "execute_calendar_workflow"
        
    except Exception as e:
        state["error"] = f"Failed to parse request: {str(e)}"
        state["next_step"] = "end"
    
    return state


def execute_calendar_workflow_node(state: CalendarState) -> CalendarState:
    """Execute calendar operations with deterministic tool calls"""
    
    try:
        action = state["action"]
        
        # Step 1: List calendars (for all actions that need calendar context)
        if action in ["create_event", "list_events", "create_calendar"]:
            calendars = list_calendar_list(max_capacity=50)
            state["available_calendars"] = calendars
            
            # Find target calendar
            calendar_name = state.get("calendar_name") or "primary"
            
            if calendar_name != "primary":
                # Search for calendar by name (strict matching to avoid wrong calendar)
                matching_cal = None
                calendar_name_lower = calendar_name.lower().strip()
                
                # Debug: Store search info
                debug_info = {
                    "searching_for": calendar_name,
                    "normalized": calendar_name_lower,
                    "total_calendars": len(calendars)
                }
                
                # Filter to only calendars we can write to
                writable_calendars = [
                    cal for cal in calendars 
                    if cal.get('accessRole') in ['owner', 'writer']
                ]
                
                debug_info["writable_count"] = len(writable_calendars)
                debug_info["writable_names"] = [cal.get('name', '') for cal in writable_calendars[:5]]
                
                # Try exact match only in writable calendars
                for cal in writable_calendars:
                    # The list_calendar_list function returns 'name' not 'summary'
                    cal_summary = cal.get("name", cal.get("summary", "")).lower().strip()
                    if cal_summary == calendar_name_lower:
                        matching_cal = cal
                        debug_info["match_type"] = "exact"
                        debug_info["matched_name"] = cal.get('name', '')
                        break
                
                # If no exact match, try partial match in user-owned calendars only
                if not matching_cal:
                    owner_calendars = [
                        cal for cal in writable_calendars 
                        if cal.get('accessRole') == 'owner'
                    ]
                    
                    debug_info["owner_count"] = len(owner_calendars)
                    debug_info["owner_names"] = [cal.get('name', '') for cal in owner_calendars[:5]]
                    
                    for cal in owner_calendars:
                        # The list_calendar_list function returns 'name' not 'summary'
                        cal_summary = cal.get("name", cal.get("summary", "")).lower().strip()
                        
                        # Allow partial match for owner calendars
                        if calendar_name_lower in cal_summary or cal_summary in calendar_name_lower:
                            matching_cal = cal
                            debug_info["match_type"] = "partial"
                            debug_info["matched_name"] = cal.get('name', '')
                            break
                
                # Store debug info in state
                state["debug_matching"] = debug_info
                
                if matching_cal:
                    # Calendar exists - use it
                    state["calendar_id"] = matching_cal.get("id")
                    # Store the actual calendar name for better messages
                    state["calendar_name"] = matching_cal.get("name", matching_cal.get("summary"))
                    # Don't create a new calendar if we're just adding events
                    if action == "create_event":
                        # Calendar found, don't mark as created
                        pass
                else:
                    # Calendar doesn't exist
                    if action == "create_event":
                        # Create calendar only if we need to add events
                        created = create_calendar_list(
                            calendar_name=calendar_name
                        )
                        state["created_calendar"] = created
                        state["calendar_id"] = created.get("id")
                    elif action == "create_calendar":
                        # Will be handled below in the action-specific section
                        state["calendar_id"] = None
            else:
                state["calendar_id"] = "primary"
        
        # Step 3: Execute the requested action
        if action == "list_calendars":
            calendars = list_calendar_list(max_capacity=50)
            state["available_calendars"] = calendars
            
        elif action == "create_calendar":
            # Check if calendar already exists (calendar_id will be set if found)
            if state.get("calendar_id"):
                # Calendar already exists, just note it
                matching_cal = None
                for cal in state.get("available_calendars", []):
                    if cal.get("id") == state["calendar_id"]:
                        matching_cal = cal
                        break
                
                if matching_cal:
                    state["created_calendar"] = matching_cal
                    state["response"] = f"ℹ️ Calendar '{matching_cal.get('summary')}' already exists. Using existing calendar."
            else:
                # Create new calendar
                created = create_calendar_list(
                    calendar_name=state.get("calendar_name", "New Calendar")
                )
                state["created_calendar"] = created
                state["calendar_id"] = created.get("id")
            
            # If there are events to add, create them too
            if state.get("events") and len(state.get("events", [])) > 0:
                created_events = []
                for event_data in state.get("events", []):
                    event = insert_calendar_event(
                        calendar_id=state["calendar_id"],
                        summary=event_data["summary"],
                        start_datetime=event_data["start_datetime"],
                        end_datetime=event_data["end_datetime"],
                        timezone=event_data.get("timezone", "Asia/Kolkata"),
                        location=event_data.get("location", ""),
                        description=event_data.get("description", "")
                    )
                    created_events.append(event)
                state["created_events"] = created_events
            
        elif action == "list_events":
            events = list_calendar_events(
                calendar_id=state["calendar_id"],
                max_capacity=20
            )
            state["created_events"] = events  # Reusing field
            
        elif action == "create_event":
            created_events = []
            for event_data in state.get("events", []):
                event = insert_calendar_event(
                    calendar_id=state["calendar_id"],
                    summary=event_data["summary"],
                    start_datetime=event_data["start_datetime"],
                    end_datetime=event_data["end_datetime"],
                    timezone=event_data.get("timezone", "Asia/Kolkata"),
                    location=event_data.get("location", ""),
                    description=event_data.get("description", "")
                )
                created_events.append(event)
            state["created_events"] = created_events
        
        state["next_step"] = "format_response"
        
    except Exception as e:
        error_msg = str(e)
        
        # Add helpful context for common errors
        if "writer access" in error_msg.lower():
            calendar_name = state.get("calendar_name", "unknown")
            calendar_id = state.get("calendar_id", "unknown")
            state["error"] = (
                f"⚠️ Cannot write to calendar '{calendar_name}' (ID: {calendar_id}). "
                f"This might be a shared calendar or Google Classroom calendar. "
                f"Try creating a new calendar with this name instead."
            )
        elif "not found" in error_msg.lower():
            state["error"] = f"⚠️ Calendar not found. Try listing your calendars first or create a new one."
        else:
            state["error"] = f"Workflow error: {error_msg}"
        
        state["next_step"] = "end"
    
    return state


def format_response_node(state: CalendarState) -> CalendarState:
    """Format final response based on execution results"""
    
    action = state.get("action")
    response_parts = []
    
    try:
        if action == "list_calendars":
            cals = state.get("available_calendars", [])
            response_parts.append(f"📅 Found {len(cals)} calendars:\n")
            
            # Group by access role
            my_cals = [c for c in cals if c.get('accessRole') == 'owner']
            shared_cals = [c for c in cals if c.get('accessRole') in ['writer', 'reader']]
            
            if my_cals:
                response_parts.append("**My Calendars (Owner):**")
                for cal in my_cals[:10]:
                    cal_name = cal.get('name', cal.get('summary', 'Untitled'))
                    primary_mark = " ⭐ (Primary)" if cal.get('primary') else ""
                    response_parts.append(f"  • {cal_name}{primary_mark}")
            
            if shared_cals:
                response_parts.append("\n**Shared Calendars:**")
                for cal in shared_cals[:5]:
                    cal_name = cal.get('name', cal.get('summary', 'Untitled'))
                    access = cal.get('accessRole', '').upper()
                    response_parts.append(f"  • {cal_name} ({access})")
        
        elif action == "create_calendar":
            cal = state.get("created_calendar", {})
            cal_name = cal.get('name', cal.get('summary', 'Untitled'))
            # Check if this was an existing calendar or newly created
            if state.get("response"):
                # Already set in workflow node (existing calendar)
                response_parts.append(state["response"])
            else:
                response_parts.append(f"✅ Created calendar: '{cal_name}'")
            
            # If events were added
            if state.get("created_events"):
                events = state["created_events"]
                response_parts.append(f"\n✅ Added {len(events)} event(s):")
                for evt in events:
                    summary = evt.get('summary')
                    start = evt.get('start', {}).get('dateTime', '')
                    response_parts.append(f"  • {summary} at {start}")
        
        elif action == "list_events":
            events = state.get("created_events", [])
            cal_name = state.get("calendar_name", "your calendar")
            
            if events:
                response_parts.append(f"📆 **Upcoming Events in '{cal_name}'** ({len(events)} total):\n")
                
                from datetime import datetime
                for idx, evt in enumerate(events[:15], 1):  # Show up to 15 events
                    summary = evt.get('summary', 'Untitled Event')
                    start = evt.get('start', {})
                    end = evt.get('end', {})
                    
                    # Parse datetime with timezone awareness
                    start_dt = start.get('dateTime', start.get('date', ''))
                    end_dt = end.get('dateTime', end.get('date', ''))
                    
                    if start_dt:
                        try:
                            # Parse ISO datetime
                            if 'T' in start_dt:
                                from datetime import timezone
                                # Parse with timezone info
                                dt = datetime.fromisoformat(start_dt.replace('Z', '+00:00'))
                                
                                # Convert to local timezone (Asia/Kolkata)
                                import pytz
                                local_tz = pytz.timezone('Asia/Kolkata')
                                dt_local = dt.astimezone(local_tz)
                                
                                # Format the date and time
                                formatted_date = dt_local.strftime('%B %d, %Y')
                                formatted_time = dt_local.strftime('%I:%M %p')
                                
                                # Parse end time if available
                                if end_dt and 'T' in end_dt:
                                    end_dt_obj = datetime.fromisoformat(end_dt.replace('Z', '+00:00'))
                                    end_dt_local = end_dt_obj.astimezone(local_tz)
                                    end_time = end_dt_local.strftime('%I:%M %p')
                                    formatted_date = f"{formatted_date} from {formatted_time} to {end_time}"
                                else:
                                    formatted_date = f"{formatted_date} at {formatted_time}"
                            else:
                                # All-day event
                                dt = datetime.fromisoformat(start_dt)
                                formatted_date = dt.strftime('%B %d, %Y (All Day)')
                        except Exception as e:
                            formatted_date = start_dt
                    else:
                        formatted_date = "No date"
                    
                    location = evt.get('location', '')
                    location_str = f" 📍 {location}" if location else ""
                    
                    response_parts.append(f"{idx}. **{summary}**")
                    response_parts.append(f"   🗓️ {formatted_date}{location_str}")
                
                if len(events) > 15:
                    response_parts.append(f"\n... and {len(events) - 15} more events")
            else:
                response_parts.append(f"📆 No upcoming events found in '{cal_name}'")
                response_parts.append("\nTip: You can add events by saying 'add event to [calendar name]'")
        
        elif action == "create_event":
            events = state.get("created_events", [])
            cal_name = state.get("calendar_name", "primary")
            
            # Check if we created a new calendar or used existing one
            if state.get("created_calendar") and not any(cal.get("id") == state.get("calendar_id") 
                                                         for cal in state.get("available_calendars", [])[:-1]):
                response_parts.append(f"✅ Created new calendar: '{cal_name}'")
            else:
                response_parts.append(f"📅 Using existing calendar: '{cal_name}'")
            
            response_parts.append(f"\n✅ Added {len(events)} event(s):")
            
            import pytz
            local_tz = pytz.timezone('Asia/Kolkata')
            
            for evt in events:
                summary = evt.get('summary')
                start = evt.get('start', {}).get('dateTime', '')
                end = evt.get('end', {}).get('dateTime', '')
                
                if start:
                    try:
                        # Parse and convert to local timezone
                        dt = datetime.fromisoformat(start.replace('Z', '+00:00'))
                        dt_local = dt.astimezone(local_tz)
                        formatted_time = dt_local.strftime('%I:%M %p')
                        
                        if end:
                            end_dt = datetime.fromisoformat(end.replace('Z', '+00:00'))
                            end_local = end_dt.astimezone(local_tz)
                            end_time = end_local.strftime('%I:%M %p')
                            time_str = f"from {formatted_time} to {end_time}"
                        else:
                            time_str = f"at {formatted_time}"
                        
                        response_parts.append(f"  • {summary} {time_str}")
                    except:
                        response_parts.append(f"  • {summary} at {start}")
                else:
                    response_parts.append(f"  • {summary}")
            
            response_parts.append("\n📱 Check your Google Calendar app to see the events!")
        
        state["response"] = "\n".join(response_parts)
        
    except Exception as e:
        state["response"] = f"⚠️ Response formatting error: {str(e)}"
    
    state["next_step"] = "end"
    return state


def general_response_node(state: CalendarState) -> CalendarState:
    """Handle non-calendar general conversation"""
    
    messages = state.get("messages", [])
    
    try:
        # Build conversation for LLM
        llm_messages = [
            {"role": "system", "content": "You are a helpful calendar assistant. Be concise and friendly."}
        ]
        
        # Add recent conversation history
        for msg in messages[-4:]:  # Last 2 exchanges
            # Handle both dict and Message objects
            if isinstance(msg, dict):
                llm_messages.append({
                    "role": msg.get("role", "user"),
                    "content": msg.get("content", "")
                })
            else:
                # LangGraph Message object
                role = "assistant" if hasattr(msg, 'type') and msg.type == "ai" else "user"
                content = str(msg.content) if hasattr(msg, 'content') else ""
                llm_messages.append({"role": role, "content": content})
        
        # Add current message
        llm_messages.append({"role": "user", "content": state["user_message"]})
        
        response = client.chat.completions.create(
            model=MODEL,
            messages=llm_messages,
            temperature=0.7,
            max_tokens=300
        )
        
        state["response"] = response.choices[0].message.content
        
    except Exception as e:
        state["response"] = f"I can help with calendar tasks. Try asking about creating events or listing calendars!"
    
    state["next_step"] = "end"
    return state


def error_node(state: CalendarState) -> CalendarState:
    """Handle errors gracefully"""
    error_msg = state.get("error", "An unknown error occurred")
    state["response"] = f"⚠️ {error_msg}\n\nPlease try rephrasing your request."
    state["next_step"] = "end"
    return state
