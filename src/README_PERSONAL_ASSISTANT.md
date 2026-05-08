# Personal Assistant Agent

This is the implementation for **Part II** of the COMP4901B project - a realistic agent with multiple tools for daily task automation.

## Overview

The Personal Assistant Agent is a multi-tool LLM agent that can help users with daily tasks such as:

1. **Daily Briefing**: Retrieve daily news and calendar events
2. **Trip Planning**: Search flights and hotels for a destination
3. **Work Schedule Summarization**: Retrieve tasks from Todoist, events from Google Calendar, and generate a prioritized timetable

## Tools Implemented

| Tool | Description | API Required |
|------|-------------|--------------|
| `get_daily_news` | Get top news headlines | NewsAPI |
| `search_flights` | Search flights via Google Flights | None (scraping) |
| `search_hotels` | Search hotels via Google Maps | Google Maps API |
| `get_calendar_events` | Get events from Google Calendar | Google OAuth |
| `get_todoist_tasks` | Get tasks from Todoist | Todoist API |
| `create_notion_page` | Create summary pages in Notion | Notion API |
| `provide_response` | Final response to user | N/A |

## Setup

### 1. Install Dependencies

```bash
# Activate your virtual environment
source .venv/bin/activate

# Install required packages
pip install newsapi-python fast-flights googlemaps notion-client gcsa todoist-api-python
```

### 2. Configure API Keys

Edit the `.env` file in the project root and fill in your API keys:

```bash
# News API (https://newsapi.org/register)
NEWSAPI_KEY=your_newsapi_key_here

# Google Maps API (https://console.cloud.google.com/)
GOOGLE_MAPS_API_KEY=your_google_maps_api_key_here

# Notion API (https://www.notion.so/my-integrations)
NOTION_TOKEN=your_notion_integration_token_here
NOTION_PAGE_ID=your_parent_page_id_here

# Todoist API (https://todoist.com/app/settings/integrations/developer)
TODOIST_API_KEY=your_todoist_api_key_here

# Google Calendar (email for gcsa library)
GOOGLE_CALENDAR_EMAIL=your_email@gmail.com
```

### 3. Google Calendar OAuth Setup

For Google Calendar access:

1. Go to [Google Cloud Console](https://console.cloud.google.com/)
2. Enable "Google Calendar API"
3. Create OAuth 2.0 credentials (Desktop application)
4. Download `credentials.json` to `~/.credentials/` directory
5. The first run will prompt you to authorize access

## Usage

### Interactive Mode (Default)

```bash
python src/personal_assistant.py
```

This starts an interactive chat where you can ask the agent to do various tasks.

### Demo Modes

**Daily Briefing**:
```bash
python src/personal_assistant.py --mode daily-briefing
```

**Trip Planner**:
```bash
python src/personal_assistant.py --mode trip-planner --from-airport HKG --to-airport NRT
```

**Work Schedule Summarizer**:
```bash
python src/personal_assistant.py --mode work-schedule --weeks 2
```

### CLI Arguments

| Argument | Description | Default |
|----------|-------------|---------|
| `--mode` | Operation mode: `interactive`, `daily-briefing`, `trip-planner`, `work-schedule` | `interactive` |
| `--from-airport` | Departure airport IATA code (trip-planner) | `HKG` |
| `--to-airport` | Arrival airport IATA code (trip-planner) | `NRT` |
| `--departure-date` | Departure date YYYY-MM-DD (trip-planner) | 30 days from now |
| `--return-date` | Return date YYYY-MM-DD (trip-planner) | 37 days from now |
| `--weeks` | Number of weeks for schedule (work-schedule) | `2` |
| `--temperature` | LLM temperature | `0.3` |
| `--max-tokens` | Max tokens for LLM | `4096` |

## Example Tasks

### Daily Briefing
```
Give me a daily briefing for today. Include top news and my calendar events.
```

### Trip Planning
```
Help me plan a trip from Hong Kong (HKG) to Tokyo (NRT) departing on 2025-02-01, returning on 2025-02-08.
Search for flights and hotels, then save the plan to Notion.
```

### Work Schedule
```
Create a work schedule summary for me:
1. Get all my pending tasks from Todoist
2. Get my calendar events for the next 2 weeks
3. Analyze the deadlines and create a prioritized timetable
4. Save the summary to Notion
```

## Architecture

The agent uses **DeepSeek API's native function/tool calling** capability:

1. User sends a request
2. LLM analyzes request and decides which tool(s) to call
3. Agent executes the tool and returns results
4. LLM processes results and decides next action
5. Repeat until LLM calls `provide_response` with final answer

```
┌──────────────┐     ┌───────────────┐     ┌──────────────┐
│   User       │────▶│  LLM (tool    │────▶│  Tool        │
│   Request    │     │  calling)     │     │  Execution   │
└──────────────┘     └───────────────┘     └──────────────┘
                            │                     │
                            │◀────────────────────┘
                            │   tool results
                            ▼
                     ┌───────────────┐
                     │  Final        │
                     │  Response     │
                     └───────────────┘
```

## Files

- `src/personal_assistant.py` - Main agent implementation
- `AGENTPLAN.md` - Detailed implementation plan and checklist
- `.env` - API key configuration (not committed)

## Notes

- All tools gracefully handle missing API keys and return appropriate error messages
- The agent will continue to work even if some tools are not configured
- Tool results are truncated in the trajectory to prevent context overflow
- The Notion markdown-to-blocks converter supports headings, bullet points, numbered lists, and paragraphs
