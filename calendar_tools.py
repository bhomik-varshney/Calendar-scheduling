import json
from google_apis import create_service

client_secret = 'client_secret.json'

def construct_google_calendar_client(client_secret):
    """
    Constructs a Google Calendar API client.

    Parameters:
    - client_secret (str): The path to the client secret JSON file.

    Returns:
    - service: The Google Calendar API service instance.
    """
    API_NAME = 'calendar'
    API_VERSION = 'v3'
    SCOPES = ['https://www.googleapis.com/auth/calendar']
    service = create_service(client_secret, API_NAME, API_VERSION, SCOPES)
    return service

calendar_service = construct_google_calendar_client(client_secret)

def create_calendar_list(calendar_name: str) -> dict:
    """
    Creates a new calendar.

    Parameters:
    - calendar_name (str): The name of the new calendar.

    Returns:
    - dict: A dictionary containing the ID and details of the newly created calendar.
    """
    calendar_body = {
        'summary': calendar_name,
        'timeZone': 'UTC'
    }
    # Use calendars().insert() to create a new calendar, not calendarList().insert()
    created_calendar = calendar_service.calendars().insert(body=calendar_body).execute()
    
    return {
        'id': created_calendar.get('id'),
        'summary': created_calendar.get('summary'),
        'description': created_calendar.get('description', ''),
        'timeZone': created_calendar.get('timeZone')
    }

def list_calendar_list(max_capacity: int = 200) -> list:
    """
    Lists calendar lists until the total number of items reaches max_capacity.
    
    Parameters:
    - max_capacity (int): The maximum number of calendar lists to retrieve. Defaults to 200.
    
    Returns:
    - list: A list of dictionaries containing cleaned calendar list information with 'id', 'name', and 'description'.
    """
    if isinstance(max_capacity, str):
        max_capacity = int(max_capacity)

    all_calendars = []
    all_calendars_cleaned = []
    next_page_token = None
    capacity_tracker = 0

    while True:
        calendar_list = calendar_service.calendarList().list(
            maxResults=min(200, max_capacity - capacity_tracker),
            pageToken= next_page_token
        ).execute()
        calendars = calendar_list.get('items',[])
        all_calendars.extend(calendars)
        capacity_tracker += len(calendars)
        if capacity_tracker >= max_capacity:
            break
        next_page_token = calendar_list.get('nextPageToken')
        if not next_page_token:
            break

    for calendar in all_calendars:
        all_calendars_cleaned.append(
            {
                'id': calendar['id'],
                'name': calendar['summary'],
                'description': calendar.get('description', ''),
                'accessRole': calendar.get('accessRole', ''),  # owner, writer, reader
                'primary': calendar.get('primary', False)
            })
    
    # Sort calendars: primary first, then owners, then writers, then readers
    def calendar_sort_key(cal):
        if cal.get('primary'):
            return 0
        elif cal.get('accessRole') == 'owner':
            return 1
        elif cal.get('accessRole') == 'writer':
            return 2
        else:
            return 3
    
    all_calendars_cleaned.sort(key=calendar_sort_key)
    
    return all_calendars_cleaned


def list_calendar_events(calendar_id: str, max_capacity: int = 20) -> list:
    """
    Lists events from a specified calendar until the total number of events reaches max_capacity.
    
    Parameters:
    - calendar_id (str): The ID of the calendar from which to list events.
    - max_capacity (int): The maximum number of events to retrieve. Defaults to 20.
    
    Returns:
    - list: A list of events from the specified calendar (upcoming events only).
    """
    if isinstance(max_capacity, str):
        max_capacity = int(max_capacity)
    
    from datetime import datetime, timezone
    
    all_events = []
    next_page_token = None
    capacity_tracker = 0
    
    # Get current time in RFC3339 format (ISO 8601)
    now = datetime.now(timezone.utc).isoformat()
    
    while True:
        events_list = calendar_service.events().list(
            calendarId=calendar_id,
            maxResults=min(250, max_capacity - capacity_tracker),
            pageToken=next_page_token,
            timeMin=now,  # Only fetch events starting from now
            singleEvents=True,  # Expand recurring events
            orderBy='startTime'  # Order by start time (required when using singleEvents)
        ).execute()
        events = events_list.get('items', [])
        all_events.extend(events)
        capacity_tracker += len(events)
        if capacity_tracker >= max_capacity:
            break
        next_page_token = events_list.get('nextPageToken')
        if not next_page_token:
            break
    return all_events


def insert_calendar_event(
    calendar_id: str, 
    summary: str, 
    start_datetime: str, 
    end_datetime: str, 
    timezone: str = "UTC", 
    location: str = "", 
    description: str = "", 
    attendees: list = None
) -> dict:
    """
    Inserts an event into the specified calendar.
    
    Parameters:
    - calendar_id (str): The ID of the calendar where the event will be inserted.
    - summary (str): The title/summary of the event.
    - start_datetime (str): Start date-time in ISO format (e.g., '2023-10-01T10:00:00').
    - end_datetime (str): End date-time in ISO format (e.g., '2023-10-01T11:00:00').
    - timezone (str): Timezone for the event. Defaults to 'UTC'.
    - location (str): Location of the event. Defaults to ''.
    - description (str): Description of the event. Defaults to ''.
    - attendees (list): List of attendee email addresses. Defaults to None.
    
    Returns:
    - dict: The created event details.
    """
    event_body = {
        'summary': summary,
        'location': location,
        'description': description,
        'start': {
            'dateTime': start_datetime,
            'timeZone': timezone,
        },
        'end': {
            'dateTime': end_datetime,
            'timeZone': timezone,
        }
    }
    
    if attendees:
        event_body['attendees'] = [{'email': email} for email in attendees]
    
    event = calendar_service.events().insert(
        calendarId=calendar_id,
        body=event_body
    ).execute()
    
    return {
        'id': event.get('id'),
        'summary': event.get('summary'),
        'start': event.get('start'),
        'end': event.get('end'),
        'htmlLink': event.get('htmlLink')
    }