"""
Personal Assistant Agent with Multiple Tools

This module implements a multi-tool personal assistant agent that can:
1. Retrieve daily news using NewsAPI
2. Search flights using fast-flights (Google Flights scraper)
3. Search hotels using Google Maps Places API
4. Get events from Google Calendar
5. Get tasks from Todoist
6. Create summary pages in Notion

Tool Calling Architecture:
- Uses DeepSeek API's native function/tool calling capability
- Tools are defined as JSON schemas following OpenAI function calling format
- Tool results are inserted into the message history as tool messages
- The LLM autonomously decides when to call tools and when to stop

Demo Tasks:
1. Daily Briefing: Get news + today's calendar events
2. Trip Planner: Search flights + hotels for a destination
3. Work Schedule Summarizer: Get Todoist tasks + 2-week calendar events, generate timetable
"""

import os
import re
import json
import requests
from datetime import datetime, date, timedelta
from typing import Optional, Literal, Any, Callable
from dataclasses import dataclass, field
from dotenv import load_dotenv
from openai import OpenAI

# External library imports
from newsapi import NewsApiClient
from fast_flights import FlightData, Passengers, get_flights
import googlemaps
from notion_client import Client as NotionClient
from gcsa.google_calendar import GoogleCalendar
from gcsa.event import Event as GCSAEvent
from todoist_api_python.api import TodoistAPI

from trafilatura import fetch_url, extract
from trafilatura.settings import Extractor

# Load environment variables from .env file
load_dotenv()


# =============================================================================
# CONFIGURATION
# =============================================================================

MAX_STEPS = 20
DEFAULT_MAX_TOKENS = 4096
DEFAULT_TEMPERATURE = 0.3


# =============================================================================
# DATA CLASSES
# =============================================================================

@dataclass
class SearchResult:
    """Represents a single search result from Serper API."""
    title: str
    snippet: str
    link: str
    position: int = 0


@dataclass
class BrowseResult:
    """Represents the result of browsing a web page."""
    url: str
    title: str
    content: str
    success: bool = True
    error: str = ""


@dataclass
class AgentStep:
    """Represents a single step in the agent's trajectory."""
    step_number: int
    tool_name: str
    arguments: dict
    result: str


@dataclass
class AgentTrajectory:
    """Represents the complete trajectory of an agent handling a request."""
    request: str
    steps: list = field(default_factory=list)
    final_response: str = ""


# =============================================================================
# TOOL SCHEMAS (OpenAI Function Calling Format)
# =============================================================================

GET_DAILY_NEWS_SCHEMA = {
    "type": "function",
    "function": {
        "name": "get_daily_news",
        "description": "Retrieve top news headlines from BBC News. Use this to get international news for a daily briefing.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Keywords to search for in news articles. Optional."
                },
                "page_size": {
                    "type": "integer",
                    "description": "Number of articles to return (max 100). Default is 10."
                }
            },
            "required": []
        }
    }
}

# Tool schema for web search (borrowed from original agent)
WEB_SEARCH_SCHEMA = {
    "type": "function",
    "function": {
        "name": "web_search",
        "description": "Perform a Google search to find information. Use this to search for local news, specific topics, or any information not available through other tools.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "The search query. Should be concise keywords (3-6 words). Focus on the specific information needed."
                }
            },
            "required": ["query"]
        }
    }
}

# Tool schema for web browsing (borrowed from original agent)
BROWSE_WEBPAGE_SCHEMA = {
    "type": "function",
    "function": {
        "name": "browse_webpage",
        "description": "Fetch and read the full content of a specific webpage. Use this to get detailed information from a URL found in search results.",
        "parameters": {
            "type": "object",
            "properties": {
                "url": {
                    "type": "string",
                    "description": "The full URL of the webpage to browse. Must be a valid http:// or https:// URL."
                }
            },
            "required": ["url"]
        }
    }
}

SEARCH_FLIGHTS_SCHEMA = {
    "type": "function",
    "function": {
        "name": "search_flights",
        "description": "Search for available flights between two airports. Use this when the user wants to plan a trip or find flight options.",
        "parameters": {
            "type": "object",
            "properties": {
                "from_airport": {
                    "type": "string",
                    "description": "Departure airport IATA code (e.g., 'LAX', 'JFK', 'HKG')"
                },
                "to_airport": {
                    "type": "string",
                    "description": "Arrival airport IATA code (e.g., 'NRT', 'LHR', 'CDG')"
                },
                "departure_date": {
                    "type": "string",
                    "description": "Departure date in YYYY-MM-DD format"
                },
                "return_date": {
                    "type": "string",
                    "description": "Return date in YYYY-MM-DD format (for round-trip). Optional."
                },
                "passengers": {
                    "type": "integer",
                    "description": "Number of adult passengers. Default is 1."
                },
                "seat_class": {
                    "type": "string",
                    "enum": ["economy", "premium-economy", "business", "first"],
                    "description": "Seat class preference. Default is 'economy'."
                }
            },
            "required": ["from_airport", "to_airport", "departure_date"]
        }
    }
}

SEARCH_HOTELS_SCHEMA = {
    "type": "function",
    "function": {
        "name": "search_hotels",
        "description": "Search for hotels in a specific location using Google Maps. Use this when the user is planning a trip and needs accommodation options.",
        "parameters": {
            "type": "object",
            "properties": {
                "location": {
                    "type": "string",
                    "description": "City name or address to search hotels near (e.g., 'Tokyo, Japan' or 'Times Square, New York')"
                },
                "radius": {
                    "type": "integer",
                    "description": "Search radius in meters. Default is 5000 (5km)."
                }
            },
            "required": ["location"]
        }
    }
}

GET_CALENDAR_EVENTS_SCHEMA = {
    "type": "function",
    "function": {
        "name": "get_calendar_events",
        "description": "Retrieve events from Google Calendar within a date range. Use this for daily briefings or schedule planning.",
        "parameters": {
            "type": "object",
            "properties": {
                "start_date": {
                    "type": "string",
                    "description": "Start date in YYYY-MM-DD format. Default is today."
                },
                "end_date": {
                    "type": "string",
                    "description": "End date in YYYY-MM-DD format. Default is same as start_date."
                }
            },
            "required": []
        }
    }
}

GET_TODOIST_TASKS_SCHEMA = {
    "type": "function",
    "function": {
        "name": "get_todoist_tasks",
        "description": "Retrieve tasks from Todoist. Use this for work schedule planning or task overview.",
        "parameters": {
            "type": "object",
            "properties": {
                "project_name": {
                    "type": "string",
                    "description": "Filter tasks by project name. Optional - if not provided, returns all tasks."
                }
            },
            "required": []
        }
    }
}

CREATE_NOTION_PAGE_SCHEMA = {
    "type": "function",
    "function": {
        "name": "create_notion_page",
        "description": "Create a new page in Notion to save a summary or report. Use this to save briefings, trip plans, or schedules.",
        "parameters": {
            "type": "object",
            "properties": {
                "title": {
                    "type": "string",
                    "description": "Title of the Notion page"
                },
                "content": {
                    "type": "string",
                    "description": "Content of the page in markdown format"
                }
            },
            "required": ["title", "content"]
        }
    }
}

PROVIDE_RESPONSE_SCHEMA = {
    "type": "function",
    "function": {
        "name": "provide_response",
        "description": "Provide the final response to the user. Call this when you have gathered all necessary information and are ready to respond.",
        "parameters": {
            "type": "object",
            "properties": {
                "response": {
                    "type": "string",
                    "description": "The final formatted response to present to the user"
                }
            },
            "required": ["response"]
        }
    }
}

# Combined tool list for the personal assistant agent
ASSISTANT_TOOLS = [
    GET_DAILY_NEWS_SCHEMA,
    WEB_SEARCH_SCHEMA,
    BROWSE_WEBPAGE_SCHEMA,
    SEARCH_FLIGHTS_SCHEMA,
    SEARCH_HOTELS_SCHEMA,
    GET_CALENDAR_EVENTS_SCHEMA,
    GET_TODOIST_TASKS_SCHEMA,
    CREATE_NOTION_PAGE_SCHEMA,
    PROVIDE_RESPONSE_SCHEMA
]


# =============================================================================
# TOOL IMPLEMENTATIONS
# =============================================================================

class NewsAPITool:
    """
    Tool for retrieving news using NewsAPI.
    
    API Documentation: https://newsapi.org/docs
    """
    
    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or os.getenv("NEWSAPI_KEY")
        if not self.api_key:
            raise ValueError("NEWSAPI_KEY is required. Set it in .env or pass it directly.")
        self.client = NewsApiClient(api_key=self.api_key)
    
    def get_top_headlines(
        self,
        query: Optional[str] = None,
        page_size: int = 10
    ) -> list[dict]:
        """
        Get top headlines from BBC News.
        
        Returns list of articles with title, description, source, url, publishedAt
        """
        try:
            response = self.client.get_top_headlines(
                sources="bbc-news",
                q=query,
                page_size=min(page_size, 100)
            )
            
            if response.get("status") != "ok":
                return []
            
            articles = []
            for article in response.get("articles", []):
                articles.append({
                    "title": article.get("title", ""),
                    "description": article.get("description", ""),
                    "source": article.get("source", {}).get("name", ""),
                    "url": article.get("url", ""),
                    "published_at": article.get("publishedAt", "")
                })
            
            return articles
            
        except Exception as e:
            print(f"NewsAPI error: {e}")
            return []


class SerperSearchTool:
    """
    Tool for performing Google searches using Serper API.
    
    Borrowed from the original agent.py implementation.
    API Documentation: https://serper.dev/
    """
    
    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or os.getenv("SERPER_API_KEY")
        if not self.api_key:
            raise ValueError("SERPER_API_KEY is required. Set it in .env or pass it directly.")
        self.endpoint = "https://google.serper.dev/search"
    
    def search(self, query: str, num_results: int = 10) -> list[SearchResult]:
        """
        Perform a Google search and return results.
        
        Args:
            query: Search query string
            num_results: Number of results to return (default 10)
            
        Returns:
            List of SearchResult objects
        """
        headers = {
            "X-API-KEY": self.api_key,
            "Content-Type": "application/json"
        }
        
        payload = {
            "q": query,
            "num": num_results
        }
        
        try:
            response = requests.post(
                self.endpoint,
                headers=headers,
                json=payload,
                timeout=30
            )
            response.raise_for_status()
            data = response.json()
            
            results = []
            organic_results = data.get("organic", [])
            
            for i, item in enumerate(organic_results[:num_results]):
                results.append(SearchResult(
                    title=item.get("title", ""),
                    snippet=item.get("snippet", ""),
                    link=item.get("link", ""),
                    position=i + 1
                ))
            
            return results
            
        except Exception as e:
            print(f"Serper search error: {e}")
            return []


class WebBrowsingTool:
    """
    Tool for browsing and extracting content from web pages.
    
    Borrowed from the original agent.py implementation.
    Uses trafilatura for content extraction.
    """
    
    def __init__(self, max_content_length: int = 16384):
        self.max_content_length = max_content_length
    
    def browse(self, url: str) -> BrowseResult:
        """
        Fetch and extract content from a web page.
        
        Args:
            url: The URL to browse
            
        Returns:
            BrowseResult object with extracted content
        """
        try:
            # Validate URL
            if not url.startswith(("http://", "https://")):
                return BrowseResult(
                    url=url,
                    title="",
                    content="",
                    success=False,
                    error="Invalid URL. Must start with http:// or https://"
                )
            
            # Fetch the page
            downloaded = fetch_url(url)
            
            if not downloaded:
                return BrowseResult(
                    url=url,
                    title="",
                    content="",
                    success=False,
                    error="Failed to fetch the webpage. The page may not exist or be inaccessible."
                )
            
            # Extract content as markdown
            content = extract(
                downloaded,
                include_links=True,
                include_images=False,
                include_tables=True,
                output_format="markdown"
            )
            
            if not content:
                return BrowseResult(
                    url=url,
                    title="",
                    content="",
                    success=False,
                    error="Could not extract meaningful content from the page."
                )
            
            # Clean and truncate content
            content = self._clean_markdown_content(content)
            if len(content) > self.max_content_length:
                content = self._truncate_at_boundary(content, self.max_content_length)
            
            # Extract title from content (first heading or first line)
            title = ""
            lines = content.split("\n")
            for line in lines:
                line = line.strip()
                if line.startswith("#"):
                    title = line.lstrip("#").strip()
                    break
                elif line:
                    title = line[:100]
                    break
            
            return BrowseResult(
                url=url,
                title=title,
                content=content,
                success=True,
                error=""
            )
            
        except Exception as e:
            return BrowseResult(
                url=url,
                title="",
                content="",
                success=False,
                error=f"Error browsing page: {str(e)}"
            )
    
    def _clean_markdown_content(self, content: str) -> str:
        """Clean and normalize markdown content."""
        # Remove excessive newlines
        import re
        content = re.sub(r'\n{3,}', '\n\n', content)
        # Remove excessive whitespace
        content = re.sub(r' {3,}', ' ', content)
        # Strip leading/trailing whitespace
        content = content.strip()
        return content
    
    def _truncate_at_boundary(self, content: str, max_length: int) -> str:
        """Truncate content at a natural boundary (paragraph, sentence, or word)."""
        if len(content) <= max_length:
            return content
        
        # Try to truncate at paragraph boundary
        truncated = content[:max_length]
        last_para = truncated.rfind("\n\n")
        if last_para > max_length * 0.7:  # At least 70% of content
            return truncated[:last_para].strip() + "\n\n[Content truncated...]"
        
        # Try to truncate at sentence boundary
        last_sentence = max(
            truncated.rfind(". "),
            truncated.rfind("! "),
            truncated.rfind("? ")
        )
        if last_sentence > max_length * 0.7:
            return truncated[:last_sentence + 1].strip() + "\n\n[Content truncated...]"
        
        # Truncate at word boundary
        last_space = truncated.rfind(" ")
        if last_space > max_length * 0.8:
            return truncated[:last_space].strip() + "... [Content truncated]"
        
        return truncated.strip() + "... [Content truncated]"


class FlightSearchTool:
    """
    Tool for searching flights using fast-flights (Google Flights scraper).
    
    Library: https://github.com/AWeirdDev/flights
    """
    
    def search_flights(
        self,
        from_airport: str,
        to_airport: str,
        departure_date: str,
        return_date: Optional[str] = None,
        passengers: int = 1,
        seat_class: str = "economy"
    ) -> list[dict]:
        """
        Search for flights between two airports.
        
        Returns list of flights with airline, departure, arrival, duration, stops, price
        """
        try:
            # Determine trip type
            trip_type = "round-trip" if return_date else "one-way"
            
            # Build flight data
            flight_data = [
                FlightData(
                    date=departure_date,
                    from_airport=from_airport.upper(),
                    to_airport=to_airport.upper()
                )
            ]
            
            # Add return flight if round-trip
            if return_date:
                flight_data.append(
                    FlightData(
                        date=return_date,
                        from_airport=to_airport.upper(),
                        to_airport=from_airport.upper()
                    )
                )
            
            # Execute search
            result = get_flights(
                flight_data=flight_data,
                trip=trip_type,
                seat=seat_class,
                passengers=Passengers(adults=passengers),
                fetch_mode="fallback"
            )
            
            flights = []
            for flight in result.flights[:10]:  # Limit to top 10 results
                flights.append({
                    "name": flight.name if hasattr(flight, 'name') else "Unknown",
                    "departure": str(flight.departure) if hasattr(flight, 'departure') else "",
                    "arrival": str(flight.arrival) if hasattr(flight, 'arrival') else "",
                    "duration": str(flight.duration) if hasattr(flight, 'duration') else "",
                    "stops": flight.stops if hasattr(flight, 'stops') else 0,
                    "price": str(flight.price) if hasattr(flight, 'price') else "N/A",
                    "is_best": flight.is_best if hasattr(flight, 'is_best') else False
                })
            
            return flights
            
        except Exception as e:
            print(f"Flight search error: {e}")
            return []


class GoogleMapsHotelTool:
    """
    Tool for searching hotels using Google Maps Places API.
    
    API Documentation: https://developers.google.com/maps/documentation/places/web-service
    """
    
    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or os.getenv("GOOGLE_MAPS_API_KEY")
        if not self.api_key:
            raise ValueError("GOOGLE_MAPS_API_KEY is required. Set it in .env or pass it directly.")
        self.client = googlemaps.Client(key=self.api_key)
    
    def search_hotels(
        self,
        location: str,
        radius: int = 5000
    ) -> list[dict]:
        """
        Search for hotels near a location.
        
        Returns list of hotels with name, address, rating, price_level, place_id
        """
        try:
            # First, geocode the location to get coordinates
            geocode_result = self.client.geocode(location)
            if not geocode_result:
                return []
            
            lat = geocode_result[0]["geometry"]["location"]["lat"]
            lng = geocode_result[0]["geometry"]["location"]["lng"]
            
            # Search for hotels nearby
            places_result = self.client.places_nearby(
                location=(lat, lng),
                radius=radius,
                type="lodging"
            )
            
            hotels = []
            for place in places_result.get("results", [])[:10]:  # Limit to top 10
                hotels.append({
                    "name": place.get("name", ""),
                    "address": place.get("vicinity", ""),
                    "rating": place.get("rating", "N/A"),
                    "user_ratings_total": place.get("user_ratings_total", 0),
                    "price_level": place.get("price_level", "N/A"),
                    "place_id": place.get("place_id", "")
                })
            
            return hotels
            
        except Exception as e:
            print(f"Google Maps error: {e}")
            return []


class GoogleCalendarTool:
    """
    Tool for retrieving events from Google Calendar using gcsa.
    
    Library: https://google-calendar-simple-api.readthedocs.io/
    
    Requires OAuth credentials in ~/.credentials/credentials.json
    """
    
    def __init__(self, email: Optional[str] = None):
        self.email = email or os.getenv("GOOGLE_CALENDAR_EMAIL")
        self._calendar = None
    
    @property
    def calendar(self):
        """Lazy initialization of Google Calendar client."""
        if self._calendar is None:
            try:
                self._calendar = GoogleCalendar(self.email, credentials_path=os.getenv("GOOGLE_CALENDAR_CREDENTIALS_PATH"))
            except Exception as e:
                print(f"Google Calendar initialization error: {e}")
                return None
        return self._calendar
    
    def get_events(
        self,
        start_date: Optional[str] = None,
        end_date: Optional[str] = None
    ) -> list[dict]:
        """
        Get events from Google Calendar within a date range.
        
        Returns list of events with title, start, end, location, description
        """
        if self.calendar is None:
            return [{"error": "Google Calendar not configured. Please set up OAuth credentials."}]
        
        try:
            # Parse dates
            if start_date:
                time_min = datetime.strptime(start_date, "%Y-%m-%d")
            else:
                time_min = datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)
            
            if end_date:
                time_max = datetime.strptime(end_date, "%Y-%m-%d").replace(hour=23, minute=59, second=59)
            else:
                time_max = time_min.replace(hour=23, minute=59, second=59)
            
            # Get events
            events_list = list(self.calendar.get_events(time_min=time_min, time_max=time_max))
            
            events = []
            for event in events_list:
                events.append({
                    "title": event.summary if hasattr(event, 'summary') else "Untitled",
                    "start": str(event.start) if hasattr(event, 'start') else "",
                    "end": str(event.end) if hasattr(event, 'end') else "",
                    "location": event.location if hasattr(event, 'location') else "",
                    "description": event.description if hasattr(event, 'description') else ""
                })
            
            return events
            
        except Exception as e:
            print(f"Google Calendar error: {e}")
            return [{"error": str(e)}]


class TodoistTool:
    """
    Tool for retrieving tasks from Todoist.
    
    API Documentation: https://developer.todoist.com/
    """
    
    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or os.getenv("TODOIST_API_KEY")
        if not self.api_key:
            raise ValueError("TODOIST_API_KEY is required. Set it in .env or pass it directly.")
        self.client = TodoistAPI(self.api_key)
    
    def get_tasks(self, project_name: Optional[str] = None) -> list[dict]:
        """
        Get tasks from Todoist.
        
        Returns list of tasks with content, description, priority, due, project
        """
        try:
            # Get all projects first to map project_id to name
            # Note: get_projects() returns Iterator[list[Project]], so we need nested iteration
            projects = {}
            for project_page in self.client.get_projects():
                for project in project_page:
                    projects[project.id] = project.name
            
            # Filter by project if specified
            project_id = None
            if project_name:
                for pid, pname in projects.items():
                    if pname.lower() == project_name.lower():
                        project_id = pid
                        break
            
            # Get tasks - returns Iterator[list[Task]], so we need nested iteration
            tasks = []
            for task_page in self.client.get_tasks(project_id=project_id):
                for task in task_page:
                    due_info = None
                    if task.due:
                        # Convert date/datetime objects to ISO format strings for JSON serialization
                        due_date = task.due.date if hasattr(task.due, 'date') else None
                        if due_date is not None:
                            due_date = due_date.isoformat() if hasattr(due_date, 'isoformat') else str(due_date)
                        due_info = {
                            "date": due_date,
                            "string": task.due.string if hasattr(task.due, 'string') else None
                        }
                    
                    tasks.append({
                        "content": task.content,
                        "description": task.description if hasattr(task, 'description') else "",
                        "priority": task.priority,
                        "due": due_info,
                        "project": projects.get(task.project_id, "Unknown"),
                        "labels": task.labels if hasattr(task, 'labels') else [],
                        "is_completed": task.is_completed if hasattr(task, 'is_completed') else False
                    })
            
            return tasks
            
        except Exception as e:
            print(f"Todoist error: {e}")
            return [{"error": str(e)}]
    
    def get_projects(self) -> list[dict]:
        """Get all projects from Todoist."""
        try:
            # Note: get_projects() returns Iterator[list[Project]], so we need nested iteration
            projects = []
            for project_page in self.client.get_projects():
                for project in project_page:
                    projects.append({
                        "id": project.id,
                        "name": project.name,
                        "color": project.color if hasattr(project, 'color') else None
                    })
            return projects
        except Exception as e:
            print(f"Todoist error: {e}")
            return [{"error": str(e)}]


class NotionTool:
    """
    Tool for creating pages in Notion.
    
    API Documentation: https://developers.notion.com/
    """
    
    def __init__(self, token: Optional[str] = None, parent_page_id: Optional[str] = None):
        self.token = token or os.getenv("NOTION_TOKEN")
        self.parent_page_id = parent_page_id or os.getenv("NOTION_PAGE_ID")
        
        if not self.token:
            raise ValueError("NOTION_TOKEN is required. Set it in .env or pass it directly.")
        
        self.client = NotionClient(auth=self.token)
    
    def _parse_inline_formatting(self, text: str) -> list[dict]:
        """
        Parse markdown inline formatting and convert to Notion rich text objects.
        
        Supports:
        - **bold** or __bold__
        - *italic* or _italic_
        - `code`
        - [link text](url)
        - ~~strikethrough~~
        """
        rich_text_objects = []
        
        # Pattern to match markdown formatting
        # Order matters: check for bold (** or __) before italic (* or _)
        pattern = r'(\*\*(.+?)\*\*|__(.+?)__|~~(.+?)~~|\*(.+?)\*|_([^_]+?)_|`([^`]+?)`|\[([^\]]+?)\]\(([^)]+?)\))'
        
        last_end = 0
        for match in re.finditer(pattern, text):
            # Add any plain text before this match
            if match.start() > last_end:
                plain_text = text[last_end:match.start()]
                if plain_text:
                    rich_text_objects.append({
                        "type": "text",
                        "text": {"content": plain_text, "link": None},
                        "annotations": {
                            "bold": False,
                            "italic": False,
                            "strikethrough": False,
                            "underline": False,
                            "code": False,
                            "color": "default"
                        }
                    })
            
            full_match = match.group(0)
            
            # Determine the type of formatting
            if full_match.startswith('**') or full_match.startswith('__'):
                # Bold
                content = match.group(2) or match.group(3)
                rich_text_objects.append({
                    "type": "text",
                    "text": {"content": content, "link": None},
                    "annotations": {
                        "bold": True,
                        "italic": False,
                        "strikethrough": False,
                        "underline": False,
                        "code": False,
                        "color": "default"
                    }
                })
            elif full_match.startswith('~~'):
                # Strikethrough
                content = match.group(4)
                rich_text_objects.append({
                    "type": "text",
                    "text": {"content": content, "link": None},
                    "annotations": {
                        "bold": False,
                        "italic": False,
                        "strikethrough": True,
                        "underline": False,
                        "code": False,
                        "color": "default"
                    }
                })
            elif full_match.startswith('`'):
                # Code
                content = match.group(7)
                rich_text_objects.append({
                    "type": "text",
                    "text": {"content": content, "link": None},
                    "annotations": {
                        "bold": False,
                        "italic": False,
                        "strikethrough": False,
                        "underline": False,
                        "code": True,
                        "color": "default"
                    }
                })
            elif full_match.startswith('['):
                # Link
                link_text = match.group(8)
                url = match.group(9)
                rich_text_objects.append({
                    "type": "text",
                    "text": {"content": link_text, "link": {"url": url}},
                    "annotations": {
                        "bold": False,
                        "italic": False,
                        "strikethrough": False,
                        "underline": False,
                        "code": False,
                        "color": "default"
                    }
                })
            elif full_match.startswith('*') or full_match.startswith('_'):
                # Italic (single * or _)
                content = match.group(5) or match.group(6)
                rich_text_objects.append({
                    "type": "text",
                    "text": {"content": content, "link": None},
                    "annotations": {
                        "bold": False,
                        "italic": True,
                        "strikethrough": False,
                        "underline": False,
                        "code": False,
                        "color": "default"
                    }
                })
            
            last_end = match.end()
        
        # Add any remaining plain text after the last match
        if last_end < len(text):
            remaining = text[last_end:]
            if remaining:
                rich_text_objects.append({
                    "type": "text",
                    "text": {"content": remaining, "link": None},
                    "annotations": {
                        "bold": False,
                        "italic": False,
                        "strikethrough": False,
                        "underline": False,
                        "code": False,
                        "color": "default"
                    }
                })
        
        # If no formatting was found, return the original text as a single rich text object
        if not rich_text_objects:
            rich_text_objects.append({
                "type": "text",
                "text": {"content": text, "link": None},
                "annotations": {
                    "bold": False,
                    "italic": False,
                    "strikethrough": False,
                    "underline": False,
                    "code": False,
                    "color": "default"
                }
            })
        
        return rich_text_objects
    
    def _markdown_to_blocks(self, content: str) -> list[dict]:
        """Convert markdown content to Notion blocks with proper rich text formatting."""
        blocks = []
        lines = content.split('\n')
        
        i = 0
        while i < len(lines):
            line = lines[i]
            
            # Skip empty lines
            if not line.strip():
                i += 1
                continue
            
            # Headings
            if line.startswith('### '):
                blocks.append({
                    "object": "block",
                    "type": "heading_3",
                    "heading_3": {
                        "rich_text": self._parse_inline_formatting(line[4:])
                    }
                })
            elif line.startswith('## '):
                blocks.append({
                    "object": "block",
                    "type": "heading_2",
                    "heading_2": {
                        "rich_text": self._parse_inline_formatting(line[3:])
                    }
                })
            elif line.startswith('# '):
                blocks.append({
                    "object": "block",
                    "type": "heading_1",
                    "heading_1": {
                        "rich_text": self._parse_inline_formatting(line[2:])
                    }
                })
            # Bullet points
            elif line.startswith('- ') or line.startswith('* '):
                blocks.append({
                    "object": "block",
                    "type": "bulleted_list_item",
                    "bulleted_list_item": {
                        "rich_text": self._parse_inline_formatting(line[2:])
                    }
                })
            # Numbered lists
            elif re.match(r'^\d+\. ', line):
                text = re.sub(r'^\d+\. ', '', line)
                blocks.append({
                    "object": "block",
                    "type": "numbered_list_item",
                    "numbered_list_item": {
                        "rich_text": self._parse_inline_formatting(text)
                    }
                })
            # Dividers
            elif line.strip() == '---':
                blocks.append({
                    "object": "block",
                    "type": "divider",
                    "divider": {}
                })
            # Regular paragraph
            else:
                blocks.append({
                    "object": "block",
                    "type": "paragraph",
                    "paragraph": {
                        "rich_text": self._parse_inline_formatting(line)
                    }
                })
            
            i += 1
        
        return blocks
    
    def create_page(
        self,
        title: str,
        content: str,
        parent_page_id: Optional[str] = None
    ) -> dict:
        """
        Create a new page in Notion.
        
        Returns dict with page_id and url on success, or error message
        
        Note: Notion API has a limit of 100 blocks per request. This method
        handles content with more than 100 blocks by creating the page with
        the first batch and appending the rest.
        """
        try:
            parent_id = parent_page_id or self.parent_page_id
            if not parent_id:
                return {"error": "No parent page ID specified. Set NOTION_PAGE_ID in .env or pass parent_page_id."}
            
            # Convert markdown content to Notion blocks
            blocks = self._markdown_to_blocks(content)
            
            # Notion API limit: max 100 blocks per request
            BLOCK_LIMIT = 100
            
            # Create the page with the first batch of blocks (up to 100)
            initial_blocks = blocks[:BLOCK_LIMIT]
            response = self.client.pages.create(
                parent={"type": "page_id", "page_id": parent_id},
                properties={
                    "title": {
                        "title": [{"type": "text", "text": {"content": title}}]
                    }
                },
                children=initial_blocks
            )
            
            page_id = response.get("id", "")
            
            # If there are more blocks, append them in batches
            if len(blocks) > BLOCK_LIMIT:
                remaining_blocks = blocks[BLOCK_LIMIT:]
                
                # Append remaining blocks in batches of 100
                for i in range(0, len(remaining_blocks), BLOCK_LIMIT):
                    batch = remaining_blocks[i:i + BLOCK_LIMIT]
                    self.client.blocks.children.append(
                        block_id=page_id,
                        children=batch
                    )
            
            return {
                "success": True,
                "page_id": page_id,
                "url": response.get("url", "")
            }
            
        except Exception as e:
            print(f"Notion error: {e}")
            return {"error": str(e)}


# =============================================================================
# LLM CLIENT
# =============================================================================

class DeepSeekLLM:
    """
    LLM client for DeepSeek using OpenAI-compatible API.
    
    API Documentation: https://api-docs.deepseek.com/
    - Base URL: https://api.deepseek.com
    - Model: deepseek-chat
    
    Supports both regular chat completion and function/tool calling.
    """
    
    def __init__(self, api_key: Optional[str] = None, timeout: float = 120.0):
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        if not self.api_key:
            raise ValueError("OPENAI_API_KEY (DeepSeek) is required. Set it in .env or pass it directly.")
        
        self.client = OpenAI(
            api_key=self.api_key,
            base_url="https://api.deepseek.com",
            timeout=timeout
        )
        self.model = "deepseek-chat"
    
    def generate(
        self,
        messages: list,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        temperature: float = DEFAULT_TEMPERATURE
    ) -> str:
        """Generate a response from the model."""
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                max_tokens=max_tokens,
                temperature=temperature
            )
            content = response.choices[0].message.content
            return content.strip() if content else ""
        except Exception as e:
            print(f"LLM generation error: {e}")
            return ""
    
    def generate_with_tools(
        self,
        messages: list,
        tools: list,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        temperature: float = DEFAULT_TEMPERATURE,
        tool_choice: Any = "auto"
    ) -> tuple[Optional[str], Optional[list], dict]:
        """
        Generate a response with tool calling capability.
        
        Returns:
            Tuple of (content, tool_calls, raw_message_dict)
        """
        try:
            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                tools=tools,
                tool_choice=tool_choice,
                max_tokens=max_tokens,
                temperature=temperature
            )
            
            message = response.choices[0].message
            
            # Convert to dict for message history
            raw_message: dict[str, Any] = {
                "role": "assistant",
                "content": message.content or ""
            }
            
            if message.tool_calls:
                raw_message["tool_calls"] = [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.function.name,
                            "arguments": tc.function.arguments
                        }
                    }
                    for tc in message.tool_calls
                ]
            
            return message.content, message.tool_calls, raw_message
            
        except Exception as e:
            print(f"LLM generation with tools error: {e}")
            return None, None, {"role": "assistant", "content": f"Error: {str(e)}"}


# =============================================================================
# PERSONAL ASSISTANT AGENT
# =============================================================================

class PersonalAssistantAgent:
    """
    Multi-tool personal assistant agent for daily tasks.
    
    This agent uses the DeepSeek API's native function/tool calling capability to:
    1. Understand user requests
    2. Autonomously decide which tools to use
    3. Gather information from multiple sources
    4. Synthesize and present results
    5. Optionally save summaries to Notion
    
    Available tools:
    - get_daily_news: Get news headlines
    - search_flights: Search for flights
    - search_hotels: Search for hotels
    - get_calendar_events: Get calendar events
    - get_todoist_tasks: Get Todoist tasks
    - create_notion_page: Save summary to Notion
    - provide_response: Return final response to user
    """
    
    SYSTEM_PROMPT_TEMPLATE = """You are a helpful personal assistant that can help with daily tasks.

**Current Date:** {current_date}

You have access to several tools:

1. **get_daily_news**: Get top news headlines from BBC News
2. **web_search**: Perform a Google search to find information (use for local news, specific topics)
3. **browse_webpage**: Fetch and read the full content of a specific webpage
4. **search_flights**: Search for flight options between airports
5. **search_hotels**: Search for hotels in a specific location
6. **get_calendar_events**: Get events from Google Calendar
7. **get_todoist_tasks**: Get tasks from Todoist
8. **create_notion_page**: Create a summary page in Notion
9. **provide_response**: Provide the final response to the user

## Task Workflows:

### Daily Briefing
When the user asks for a daily briefing:
1. Call get_daily_news to get latest headlines from BBC News
2. Call web_search to search for local news (e.g., "Hong Kong news today" or the user's location)
3. If you find interesting local news URLs from the search, use browse_webpage to get more details
4. Call get_calendar_events for today's events
5. Compile a clear summary with both international (BBC) and local news
6. Optionally save to Notion if requested
7. Call provide_response with the formatted briefing

### Trip Planning
When the user wants to plan a trip:
1. Call search_flights with the specified airports and dates
2. Call search_hotels for the destination
3. Compile flight and hotel options
4. Optionally save to Notion if requested
5. Call provide_response with the trip plan

### Work Schedule Summary
When the user wants a work schedule summary:
1. Call get_todoist_tasks to get pending tasks
2. Call get_calendar_events for the next 2 weeks
3. Analyze deadlines and priorities
4. Generate a suggested timetable
5. Optionally save to Notion if requested
6. Call provide_response with the schedule

### Research Tasks
When the user wants to research a topic:
1. Use web_search to find relevant information
2. Use browse_webpage to read full articles from promising search results
3. Compile the information into a comprehensive summary
4. Optionally save to Notion if requested
5. Call provide_response with the research findings

## Response Guidelines:
- Be clear and well-organized in your responses
- Use bullet points and sections for readability
- Include all relevant details from the tool results
- If a tool fails, inform the user and continue with available data
- Always call provide_response at the end with your final response

## IMPORTANT: Formatting for Notion Pages
When creating content for Notion pages (via create_notion_page), use markdown formatting:
- **Bold text** for emphasis using double asterisks
- *Italic text* for emphasis using single asterisks
- Include hyperlinks for news articles using markdown link syntax: [Article Title](https://url.com)
- For news summaries, ALWAYS include a clickable link to the original article
- Example news item format: "- [News Headline](https://article-url.com) - Brief description of the article"
- This ensures users can click through to read the full articles directly from Notion

## IMPORTANT: When calling search_flights, you MUST use:
- IATA airport codes (3-letter codes like HKG, NRT, LAX, JFK, LHR, CDG, KIX, ICN, etc.)
- Dates in YYYY-MM-DD format (e.g., 2025-12-21)
"""

    def __init__(
        self,
        llm: Optional[DeepSeekLLM] = None,
        news_tool: Optional[NewsAPITool] = None,
        flight_tool: Optional[FlightSearchTool] = None,
        hotel_tool: Optional[GoogleMapsHotelTool] = None,
        calendar_tool: Optional[GoogleCalendarTool] = None,
        todoist_tool: Optional[TodoistTool] = None,
        notion_tool: Optional[NotionTool] = None,
        max_steps: int = MAX_STEPS,
        temperature: float = DEFAULT_TEMPERATURE,
        max_tokens: int = DEFAULT_MAX_TOKENS
    ):
        self.llm = llm or DeepSeekLLM()
        self.max_steps = max_steps
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.tools = ASSISTANT_TOOLS
        
        # Initialize tools (lazy loading with error handling)
        self._news_tool = news_tool
        self._flight_tool = flight_tool
        self._hotel_tool = hotel_tool
        self._calendar_tool = calendar_tool
        self._todoist_tool = todoist_tool
        self._notion_tool = notion_tool
    
    @property
    def news_tool(self):
        if self._news_tool is None:
            try:
                self._news_tool = NewsAPITool()
            except ValueError as e:
                print(f"NewsAPI not configured: {e}")
        return self._news_tool
    
    @property
    def flight_tool(self):
        if self._flight_tool is None:
            self._flight_tool = FlightSearchTool()
        return self._flight_tool
    
    @property
    def hotel_tool(self):
        if self._hotel_tool is None:
            try:
                self._hotel_tool = GoogleMapsHotelTool()
            except ValueError as e:
                print(f"Google Maps not configured: {e}")
        return self._hotel_tool
    
    @property
    def calendar_tool(self):
        if self._calendar_tool is None:
            self._calendar_tool = GoogleCalendarTool()
        return self._calendar_tool
    
    @property
    def todoist_tool(self):
        if self._todoist_tool is None:
            try:
                self._todoist_tool = TodoistTool()
            except ValueError as e:
                print(f"Todoist not configured: {e}")
        return self._todoist_tool
    
    @property
    def notion_tool(self):
        if self._notion_tool is None:
            try:
                self._notion_tool = NotionTool()
            except ValueError as e:
                print(f"Notion not configured: {e}")
        return self._notion_tool
    
    @property
    def search_tool(self):
        if not hasattr(self, '_search_tool') or self._search_tool is None:
            try:
                self._search_tool = SerperSearchTool()
            except ValueError as e:
                print(f"Serper search not configured: {e}")
                self._search_tool = None
        return self._search_tool
    
    @property
    def browse_tool(self):
        if not hasattr(self, '_browse_tool') or self._browse_tool is None:
            self._browse_tool = WebBrowsingTool()
        return self._browse_tool
    
    @property
    def system_prompt(self) -> str:
        """Get the system prompt with the current date."""
        return self.SYSTEM_PROMPT_TEMPLATE.format(
            current_date=datetime.now().strftime("%A, %B %d, %Y")
        )
    
    def _execute_tool(self, tool_name: str, arguments: dict) -> str:
        """Execute a tool and return the result as a string."""
        try:
            if tool_name == "get_daily_news":
                if self.news_tool is None:
                    return json.dumps({"error": "NewsAPI not configured"})
                result = self.news_tool.get_top_headlines(
                    query=arguments.get("query"),
                    page_size=arguments.get("page_size", 10)
                )
                return json.dumps(result, ensure_ascii=False, indent=2)
            
            elif tool_name == "web_search":
                if self.search_tool is None:
                    return json.dumps({"error": "Serper search not configured"})
                results = self.search_tool.search(
                    query=arguments["query"],
                    num_results=arguments.get("num_results", 10)
                )
                # Convert SearchResult objects to dicts
                result_dicts = [
                    {
                        "position": r.position,
                        "title": r.title,
                        "snippet": r.snippet,
                        "link": r.link
                    }
                    for r in results
                ]
                return json.dumps(result_dicts, ensure_ascii=False, indent=2)
            
            elif tool_name == "browse_webpage":
                result = self.browse_tool.browse(url=arguments["url"])
                return json.dumps({
                    "url": result.url,
                    "title": result.title,
                    "content": result.content,
                    "success": result.success,
                    "error": result.error
                }, ensure_ascii=False, indent=2)
            
            elif tool_name == "search_flights":
                result = self.flight_tool.search_flights(
                    from_airport=arguments["from_airport"],
                    to_airport=arguments["to_airport"],
                    departure_date=arguments["departure_date"],
                    return_date=arguments.get("return_date"),
                    passengers=arguments.get("passengers", 1),
                    seat_class=arguments.get("seat_class", "economy")
                )
                return json.dumps(result, ensure_ascii=False, indent=2)
            
            elif tool_name == "search_hotels":
                if self.hotel_tool is None:
                    return json.dumps({"error": "Google Maps not configured"})
                result = self.hotel_tool.search_hotels(
                    location=arguments["location"],
                    radius=arguments.get("radius", 5000)
                )
                return json.dumps(result, ensure_ascii=False, indent=2)
            
            elif tool_name == "get_calendar_events":
                result = self.calendar_tool.get_events(
                    start_date=arguments.get("start_date"),
                    end_date=arguments.get("end_date")
                )
                return json.dumps(result, ensure_ascii=False, indent=2)
            
            elif tool_name == "get_todoist_tasks":
                if self.todoist_tool is None:
                    return json.dumps({"error": "Todoist not configured"})
                result = self.todoist_tool.get_tasks(
                    project_name=arguments.get("project_name")
                )
                return json.dumps(result, ensure_ascii=False, indent=2)
            
            elif tool_name == "create_notion_page":
                if self.notion_tool is None:
                    return json.dumps({"error": "Notion not configured"})
                result = self.notion_tool.create_page(
                    title=arguments["title"],
                    content=arguments["content"]
                )
                return json.dumps(result, ensure_ascii=False, indent=2)
            
            elif tool_name == "provide_response":
                # This is handled specially - return the response
                return arguments.get("response", "")
            
            else:
                return json.dumps({"error": f"Unknown tool: {tool_name}"})
                
        except Exception as e:
            return json.dumps({"error": str(e)})
    
    def run_task(
        self,
        user_request: str,
        print_callback: Optional[Callable] = None
    ) -> tuple[str, AgentTrajectory]:
        """
        Run a task based on the user's request.
        
        Args:
            user_request: The user's request/question
            print_callback: Optional callback for printing progress
            
        Returns:
            Tuple of (final_response, trajectory)
        """
        trajectory = AgentTrajectory(request=user_request)
        messages = [
            {"role": "system", "content": self.system_prompt},
            {"role": "user", "content": user_request}
        ]
        
        final_response = ""
        step_count = 0
        
        while step_count < self.max_steps:
            step_count += 1
            
            # Get LLM response with tools
            content, tool_calls, raw_message = self.llm.generate_with_tools(
                messages=messages,
                tools=self.tools,
                max_tokens=self.max_tokens,
                temperature=self.temperature
            )
            
            # Add assistant message to history
            messages.append(raw_message)
            
            # Print assistant content if any
            if content and print_callback:
                print_callback({"type": "assistant", "content": content})
            
            # If no tool calls, we're done
            if not tool_calls:
                if content:
                    final_response = content
                break
            
            # Process each tool call
            for tc in tool_calls:
                tool_name = tc.function.name
                try:
                    arguments = json.loads(tc.function.arguments)
                except json.JSONDecodeError:
                    arguments = {}
                
                if print_callback:
                    print_callback({
                        "type": "tool_call",
                        "tool_name": tool_name,
                        "arguments": arguments
                    })
                
                # Execute tool
                result = self._execute_tool(tool_name, arguments)
                
                # Record step
                trajectory.steps.append(AgentStep(
                    step_number=step_count,
                    tool_name=tool_name,
                    arguments=arguments,
                    result=result[:1000] if len(result) > 1000 else result  # Truncate for trajectory
                ))
                
                # Check if this is provide_response
                if tool_name == "provide_response":
                    final_response = result
                    if print_callback:
                        print_callback({
                            "type": "final_response",
                            "response": result
                        })
                    trajectory.final_response = final_response
                    return final_response, trajectory
                
                if print_callback:
                    # Truncate result for display
                    display_result = result
                    print_callback({
                        "type": "tool_result",
                        "tool_name": tool_name,
                        "result": display_result
                    })
                
                # Add tool result to messages
                messages.append({
                    "role": "tool",
                    "tool_call_id": tc.id,
                    "content": result
                })
        
        # If we exited the loop without provide_response, use last content
        if not final_response and content:
            final_response = content
        
        trajectory.final_response = final_response
        return final_response, trajectory


# =============================================================================
# DEMO FUNCTIONS
# =============================================================================

def demo_daily_briefing(agent: PersonalAssistantAgent, print_callback: Callable):
    """Run the daily briefing demo."""
    today = datetime.now().strftime("%Y-%m-%d")
    request = f"""Give me a daily briefing for today ({today}). Include:
1. Top international news headlines from BBC News
2. Local news for Hong Kong - use web_search to find "Hong Kong news today" and browse at least one relevant article for details
3. My calendar events for today

Please format it nicely with separate sections for International News, Local News, and Calendar Events.
Save it to Notion with title "Daily Briefing - {today}"."""
    
    print(f"\n{'='*60}")
    print(f"📨 USER REQUEST")
    print(f"{'='*60}")
    print(request)
    print(f"{'='*60}\n")
    
    response, trajectory = agent.run_task(request, print_callback=print_callback)
    return response, trajectory


def demo_trip_planner(
    agent: PersonalAssistantAgent,
    print_callback: Callable,
    from_location: str = "Hong Kong",
    to_location: str = "Tokyo",
    departure_date: Optional[str] = None,
    return_date: Optional[str] = None
):
    """Run the trip planner demo.
    
    Args:
        agent: The PersonalAssistantAgent instance
        print_callback: Callback for printing progress
        from_location: Natural language description of departure location (e.g., "Hong Kong", "New York City")
        to_location: Natural language description of destination (e.g., "Tokyo", "Paris, France")
        departure_date: Optional departure date in natural language (e.g., "December 21, 2025", "next Friday", "in 2 weeks")
        return_date: Optional return date in natural language (e.g., "December 27, 2025", "a week later")
    """
    # Build the date part of the request
    date_info = ""
    if departure_date and return_date:
        date_info = f"- Departure: {departure_date}\n- Return: {return_date}"
    elif departure_date:
        date_info = f"- Departure: {departure_date}\n- Return: about a week after departure"
    else:
        date_info = "- Departure: about a month from now\n- Return: about a week after departure"
    
    request = f"""Help me plan a trip:
- From: {from_location}
- To: {to_location}
{date_info}

Please:
1. Determine the appropriate IATA airport codes for both locations
2. Convert the dates to YYYY-MM-DD format
3. Search for available flights using the correct airport codes and date format
4. Search for hotels in {to_location}
5. Browse the internet for any travel advisories or tips for {to_location}
6. Compile a trip plan and save it to Notion with title "Trip Plan: {from_location} to {to_location}"
"""
    
    print(f"\n{'='*60}")
    print(f"📨 USER REQUEST")
    print(f"{'='*60}")
    print(request)
    print(f"{'='*60}\n")
    
    response, trajectory = agent.run_task(request, print_callback=print_callback)
    return response, trajectory


def demo_work_schedule(agent: PersonalAssistantAgent, print_callback: Callable, weeks: int = 2):
    """Run the work schedule summarizer demo."""
    today = datetime.now().strftime("%Y-%m-%d")
    end_date = (datetime.now() + timedelta(weeks=weeks)).strftime("%Y-%m-%d")
    
    request = f"""Create a work schedule summary for me:
1. Get all my pending tasks from Todoist
2. Get my calendar events from {today} to {end_date}
3. Analyze the deadlines and create a prioritized timetable
4. Help me search for good strategies to cram my workload.
5. Provide suggestions on what to focus on first
6. Save the summary to Notion with title "Work Schedule Summary - Week of {today}"."""
    
    print(f"\n{'='*60}")
    print(f"📨 USER REQUEST")
    print(f"{'='*60}")
    print(request)
    print(f"{'='*60}\n")
    
    response, trajectory = agent.run_task(request, print_callback=print_callback)
    return response, trajectory


# =============================================================================
# MAIN ENTRY POINT
# =============================================================================

def main():
    """Main entry point for the Personal Assistant Agent."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Personal Assistant Agent")
    parser.add_argument(
        "--mode",
        type=str,
        choices=["daily-briefing", "trip-planner", "work-schedule", "interactive"],
        default="interactive",
        help="Mode to run the agent"
    )
    parser.add_argument(
        "--from",
        dest="from_location",
        type=str,
        default="Hong Kong",
        help="Departure location in natural language (e.g., 'Hong Kong', 'New York City', 'London')"
    )
    parser.add_argument(
        "--to",
        dest="to_location",
        type=str,
        default="Tokyo",
        help="Destination in natural language (e.g., 'Tokyo', 'Paris, France', 'Osaka')"
    )
    parser.add_argument(
        "--departure-date",
        type=str,
        default=None,
        help="Departure date in natural language (e.g., 'December 21, 2025', 'next Friday', 'in 2 weeks')"
    )
    parser.add_argument(
        "--return-date",
        type=str,
        default=None,
        help="Return date in natural language (e.g., 'December 27, 2025', 'a week later')"
    )
    parser.add_argument(
        "--weeks",
        type=int,
        default=2,
        help="Number of weeks for work-schedule mode (default: 2)"
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=DEFAULT_TEMPERATURE,
        help=f"LLM temperature (default: {DEFAULT_TEMPERATURE})"
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=DEFAULT_MAX_TOKENS,
        help=f"Max tokens for LLM (default: {DEFAULT_MAX_TOKENS})"
    )
    
    args = parser.parse_args()
    
    # Track step number for verbose output
    step_counter = [0]
    
    # Create log file with timestamp
    log_filename = f"logs/agent_log_{datetime.now().strftime('%Y%m%d_%H%M%S')}.txt"
    os.makedirs("logs", exist_ok=True)
    log_file = open(log_filename, "w", encoding="utf-8")
    
    def log_and_print(message: str):
        """Print to console and write to log file."""
        print(message)
        log_file.write(message + "\n")
        log_file.flush()  # Ensure immediate write
    
    def print_callback(event):
        """Callback for printing verbose agent progress."""
        if event["type"] == "assistant":
            log_and_print(f"\n{'='*60}")
            log_and_print(f"🤖 ASSISTANT THINKING")
            log_and_print(f"{'='*60}")
            log_and_print(event['content'])
        elif event["type"] == "tool_call":
            step_counter[0] += 1
            log_and_print(f"\n{'='*60}")
            log_and_print(f"🔧 STEP {step_counter[0]}: TOOL CALL - {event['tool_name']}")
            log_and_print(f"{'='*60}")
            log_and_print(f"Tool: {event['tool_name']}")
            log_and_print(f"Arguments:")
            for key, value in event['arguments'].items():
                log_and_print(f"  • {key}: {value}")
        elif event["type"] == "tool_result":
            log_and_print(f"\n{'-'*60}")
            log_and_print(f"📋 TOOL RESULT: {event['tool_name']}")
            log_and_print(f"{'-'*60}")
            result = event.get('result', '')
            # Show more of the result (up to 3000 chars) for verbose output
            # if len(result) > 3000:
            #     log_and_print(result[:3000])
            #     log_and_print(f"\n... [truncated, {len(result) - 3000} more characters]")
            # else:
            log_and_print(result)
        elif event["type"] == "final_response":
            log_and_print(f"\n{'='*60}")
            log_and_print(f"✅ FINAL RESPONSE")
            log_and_print(f"{'='*60}")
            log_and_print(event['response'])
    
    def print_trajectory_summary(trajectory: AgentTrajectory):
        """Print a detailed trajectory summary."""
        log_and_print(f"\n{'#'*60}")
        log_and_print(f"📊 AGENT TRAJECTORY SUMMARY")
        log_and_print(f"{'#'*60}")
        log_and_print(f"\n📝 Original Request:")
        log_and_print(f"   {trajectory.request[:200]}..." if len(trajectory.request) > 200 else f"   {trajectory.request}")
        log_and_print(f"\n🔢 Total Steps: {len(trajectory.steps)}")
        log_and_print(f"\n📋 Step-by-Step Breakdown:")
        log_and_print(f"{'-'*40}")
        for i, step in enumerate(trajectory.steps, 1):
            log_and_print(f"\n  Step {i}: {step.tool_name}")
            log_and_print(f"  Arguments: {json.dumps(step.arguments, indent=4)}")
            result_preview = step.result[:300] if len(step.result) > 300 else step.result
            log_and_print(f"  Result Preview: {result_preview}...")
        log_and_print(f"\n{'-'*40}")
        log_and_print(f"✅ Task Completed Successfully")
        log_and_print(f"{'#'*60}\n")
    
    log_and_print("=" * 60)
    log_and_print("🤖 PERSONAL ASSISTANT AGENT")
    log_and_print("=" * 60)
    log_and_print(f"📅 Date/Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    log_and_print(f"📝 Log file: {log_filename}")
    log_and_print(f"🔧 Available Tools:")
    log_and_print(f"   1. get_daily_news - Retrieve news headlines from BBC News")
    log_and_print(f"   2. web_search - Perform Google search for information")
    log_and_print(f"   3. browse_webpage - Fetch and read webpage content")
    log_and_print(f"   4. search_flights - Search Google Flights")
    log_and_print(f"   5. search_hotels - Search hotels via Google Maps")
    log_and_print(f"   6. get_calendar_events - Get Google Calendar events")
    log_and_print(f"   7. get_todoist_tasks - Get Todoist tasks")
    log_and_print(f"   8. create_notion_page - Create Notion page")
    log_and_print(f"   9. provide_response - Final response to user")
    log_and_print("=" * 60)
    
    # Initialize agent
    agent = PersonalAssistantAgent(
        temperature=args.temperature,
        max_tokens=args.max_tokens
    )
    
    try:
        if args.mode == "daily-briefing":
            log_and_print("\n📰 Running Daily Briefing Demo...")
            log_and_print("-" * 40)
            step_counter[0] = 0  # Reset step counter
            response, trajectory = demo_daily_briefing(agent, print_callback)
            # print_trajectory_summary(trajectory)
            
        elif args.mode == "trip-planner":
            log_and_print(f"\n✈️ Running Trip Planner Demo: {args.from_location} → {args.to_location}")
            log_and_print("-" * 40)
            step_counter[0] = 0  # Reset step counter
            response, trajectory = demo_trip_planner(
                agent,
                print_callback,
                from_location=args.from_location,
                to_location=args.to_location,
                departure_date=args.departure_date,
                return_date=args.return_date
            )
            # print_trajectory_summary(trajectory)
            
        elif args.mode == "work-schedule":
            log_and_print(f"\n📅 Running Work Schedule Summarizer Demo ({args.weeks} weeks)...")
            log_and_print("-" * 40)
            step_counter[0] = 0  # Reset step counter
            response, trajectory = demo_work_schedule(agent, print_callback, weeks=args.weeks)
            # print_trajectory_summary(trajectory)
            
        elif args.mode == "interactive":
            log_and_print("\n💬 Interactive Mode")
            log_and_print("Type your request and press Enter. Type 'quit' to exit.")
            log_and_print("-" * 40)
            
            while True:
                try:
                    user_input = input("\n📝 Your request: ").strip()
                    log_file.write(f"\n📝 Your request: {user_input}\n")
                    log_file.flush()
                    
                    if user_input.lower() in ['quit', 'exit', 'q']:
                        log_and_print("👋 Goodbye!")
                        break
                    if not user_input:
                        continue
                    
                    log_and_print("\n🔄 Processing...")
                    step_counter[0] = 0  # Reset step counter
                    response, trajectory = agent.run_task(user_input, print_callback=print_callback)
                    # print_trajectory_summary(trajectory)
                    
                except KeyboardInterrupt:
                    log_and_print("\n👋 Goodbye!")
                    break
    
    finally:
        # Close log file
        log_and_print(f"\n📁 Log saved to: {log_filename}")
        log_file.close()


if __name__ == "__main__":
    main()
