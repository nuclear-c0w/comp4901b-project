"""
Search-Augmented LLM Agent for Question Answering

This module implements a multi-step search and reasoning agent that:
1. Analyzes questions to identify key concepts and information gaps
2. Formulates effective Google Search queries using the Serper API
3. Decides whether additional searches are needed based on current information
4. Synthesizes answers from retrieved documents

Extended with BrowsingAugmentedAgent that can:
- Perform Google searches (like SearchAugmentedAgent)
- Browse full web page contents for detailed information
- Autonomously choose between search and browse actions

Tool Calling Architecture:
- Uses DeepSeek API's native function/tool calling capability
- Tools are defined as JSON schemas following OpenAI function calling format
- Tool results are inserted into the message history as tool messages
- The LLM autonomously decides when to call tools and when to stop

Termination Conditions:
- Maximum number of steps reached (default: 5)
- Agent determines it has sufficient information to answer (stops calling tools)
- No new relevant information found in consecutive actions
"""

import os
import json
import requests
from typing import Optional, Literal, Any
from dataclasses import dataclass, field
from dotenv import load_dotenv
from openai import OpenAI
from tqdm import tqdm
from concurrent.futures import ThreadPoolExecutor, as_completed

# trafilatura for web content extraction
from trafilatura import fetch_url, extract, extract_metadata
from trafilatura.settings import Extractor

# Load environment variables from .env file
load_dotenv()


# =============================================================================
# TOOL DEFINITIONS
# =============================================================================

# Tool schema for web search
SEARCH_TOOL_SCHEMA = {
    "type": "function",
    "function": {
        "name": "web_search",
        "description": "Perform a Google search to find information. Use this when you need to find facts, dates, names, locations, or any specific information to answer a question. Returns search result snippets with titles and URLs.",
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "The search query. Should be concise keywords (3-6 words) without quotation marks. Focus on the specific information needed."
                }
            },
            "required": ["query"]
        }
    }
}

# Tool schema for web browsing
BROWSE_TOOL_SCHEMA = {
    "type": "function",
    "function": {
        "name": "browse_webpage",
        "description": "Fetch and read the full content of a specific webpage. Use ONLY when search snippets are insufficient - if the answer is visible in snippets, use provide_answer instead. Only use URLs from previous search results.",
        "parameters": {
            "type": "object",
            "properties": {
                "url": {
                    "type": "string",
                    "description": "The full URL of the webpage to browse. Must be a valid http:// or https:// URL from search results."
                }
            },
            "required": ["url"]
        }
    }
}

# Tool schema for providing final answer
ANSWER_TOOL_SCHEMA = {
    "type": "function",
    "function": {
        "name": "provide_answer",
        "description": "Provide the final answer. The answer TYPE must match the question TYPE (when→date, who→name, where→location, how many→number). Give ONLY the minimal factual answer with no explanation.",
        "parameters": {
            "type": "object",
            "properties": {
                "answer": {
                    "type": "string",
                    "description": "The final answer. Must match the question type and be ONLY the core answer (name, date, number, location, title). No explanations, context, or full sentences."
                }
            },
            "required": ["answer"]
        }
    }
}

# Combined tool list for search-only agent
SEARCH_TOOLS = [SEARCH_TOOL_SCHEMA, ANSWER_TOOL_SCHEMA]

# Combined tool list for search+browse agent  
BROWSE_TOOLS = [SEARCH_TOOL_SCHEMA, BROWSE_TOOL_SCHEMA, ANSWER_TOOL_SCHEMA]

# Configuration
MAX_SEARCH_STEPS = 5
NUM_SEARCH_RESULTS = 5
DEFAULT_MAX_TOKENS = 512
DEFAULT_TEMPERATURE = 0.3
DEFAULT_MAX_WORKERS = 10

# Browsing tool configuration
MAX_CONTENT_LENGTH = 8192  # Maximum characters to extract from a web page
BROWSE_TIMEOUT = 30  # Timeout for fetching web pages in seconds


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
    """Represents a single step in the agent's trajectory (search or browse)."""
    step_number: int
    action: Literal["search", "browse"]
    query: str = ""  # For search action
    url: str = ""  # For browse action
    num_docs_requested: int = 0
    retrieved_documents: list = field(default_factory=list)
    browsed_content: str = ""  # For browse action
    reasoning: str = ""


# Alias for backward compatibility with SearchAugmentedAgent
SearchStep = AgentStep


@dataclass
class AgentTrajectory:
    """Represents the complete trajectory of an agent answering a question."""
    question: str
    steps: list = field(default_factory=list)
    final_answer: str = ""
    total_search_steps: int = 0


class SerperSearchTool:
    """
    Tool for performing Google searches using the Serper API.
    
    API Documentation: https://serper.dev/
    - Endpoint: https://google.serper.dev/search
    - Method: POST
    - Headers: X-API-KEY, Content-Type: application/json
    - Body: {"q": "search query", "num": number_of_results}
    """
    
    def __init__(self, api_key: Optional[str] = None):
        self.api_key = api_key or os.getenv("SERPER_API_KEY")
        if not self.api_key:
            raise ValueError("SERPER_API_KEY is required. Set it in .env or pass it directly.")
        self.endpoint = "https://google.serper.dev/search"
    
    def search(self, query: str, num_results: int = NUM_SEARCH_RESULTS) -> list[SearchResult]:
        """
        Perform a Google search using Serper API.
        
        Args:
            query: The search query string
            num_results: Number of results to return (default: 5)
            
        Returns:
            List of SearchResult objects containing title, snippet, and link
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
            
            # Parse organic search results
            for i, item in enumerate(data.get("organic", [])):
                results.append(SearchResult(
                    title=item.get("title", ""),
                    snippet=item.get("snippet", ""),
                    link=item.get("link", ""),
                    position=item.get("position", i + 1)
                ))
            
            # Also include knowledge graph if available
            if "knowledgeGraph" in data:
                kg = data["knowledgeGraph"]
                results.insert(0, SearchResult(
                    title=kg.get("title", ""),
                    snippet=kg.get("description", ""),
                    link=kg.get("descriptionLink", ""),
                    position=0
                ))
            
            return results[:num_results]
            
        except requests.exceptions.RequestException as e:
            print(f"Search error: {e}")
            return []


class WebBrowsingTool:
    """
    Tool for fetching and extracting main content from web pages.
    
    Uses trafilatura for intelligent content extraction that focuses on
    the main article/content while filtering out navigation, ads, etc.
    
    Features:
    - Extracts main content from web pages in clean Markdown format
    - Includes formatting (bold, italic) and links for context
    - Handles timeouts and errors gracefully
    - Limits content length to prevent context overflow
    - Returns structured BrowseResult objects
    """
    
    def __init__(
        self,
        max_content_length: int = MAX_CONTENT_LENGTH,
        timeout: int = BROWSE_TIMEOUT
    ):
        self.max_content_length = max_content_length
        self.timeout = timeout
        
        # Configure trafilatura extractor options for clean QA-focused output
        # Using correct parameter names from trafilatura.settings.Extractor
        self.extractor_options = Extractor(
            output_format="markdown",
            comments=False,      # Skip comments section
            tables=False,        # Skip tables (often noisy infoboxes for QA)
            links=False,         # Don't include links (clutters content)
            formatting=True,     # Keep bold/italic for emphasis
            images=False,        # Skip images
            precision=True,      # Focus on main content, reduce noise
        )
    
    def browse(self, url: str) -> BrowseResult:
        """
        Fetch and extract main content from a web page in Markdown format.
        
        Args:
            url: The URL to browse
            
        Returns:
            BrowseResult containing the extracted content (Markdown), title, and status
        """
        if not url or not url.startswith(('http://', 'https://')):
            return BrowseResult(
                url=url,
                title="",
                content="",
                success=False,
                error="Invalid URL format"
            )
        
        try:
            # Fetch the page
            downloaded = fetch_url(url)
            
            if not downloaded:
                return BrowseResult(
                    url=url,
                    title="",
                    content="",
                    success=False,
                    error="Failed to fetch page"
                )
            
            # Extract metadata (title, author, date, etc.)
            metadata = extract_metadata(downloaded)
            title = metadata.title if metadata and metadata.title else ""
            
            # Extract main content in Markdown format using configured options
            content = extract(downloaded, options=self.extractor_options)
            
            if not content:
                # Try fallback with recall mode for more content (still clean)
                fallback_options = Extractor(
                    output_format="markdown",
                    comments=False,
                    tables=False,        # Keep tables off for cleaner output
                    links=False,         # Keep links off for cleaner output
                    formatting=True,
                    images=False,
                    recall=True,         # Prioritize getting more content
                )
                content = extract(downloaded, options=fallback_options)
            
            if not content:
                return BrowseResult(
                    url=url,
                    title=title,
                    content="",
                    success=False,
                    error="No content extracted from page"
                )
            
            # Clean up the content
            content = self._clean_markdown_content(content)
            
            # Truncate content if too long, trying to break at a paragraph
            if len(content) > self.max_content_length:
                content = self._truncate_at_boundary(content, self.max_content_length)
            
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
                error=f"Browsing failed: {str(e)}"
            )
    
    def _clean_markdown_content(self, content: str) -> str:
        """
        Clean up Markdown content by removing noise and formatting issues.
        
        This method aggressively cleans content for QA tasks:
        - Removes/simplifies messy markdown tables (often infoboxes)
        - Converts wiki-style links to plain text
        - Removes citation markers and reference numbers
        - Cleans up excessive whitespace and formatting artifacts
        """
        import re
        
        # Decode HTML entities
        content = content.replace('&nbsp;', ' ')
        content = content.replace('&amp;', '&')
        content = content.replace('&lt;', '<')
        content = content.replace('&gt;', '>')
        content = content.replace('&quot;', '"')
        content = content.replace('&#39;', "'")
        
        # Normalize line endings
        content = content.replace('\r\n', '\n').replace('\r', '\n')
        
        # === LINK CLEANING ===
        # Convert markdown links to plain text: [text](url) -> text
        content = re.sub(r'\[([^\]]+)\]\([^)]+\)', r'\1', content)
        
        # Remove standalone URLs that aren't useful
        content = re.sub(r'https?://[^\s\)]+', '', content)
        
        # === CITATION AND REFERENCE CLEANING ===
        # Remove citation markers like [1], [2], [citation needed], [a], etc.
        content = re.sub(r'\[\d+\]', '', content)
        content = re.sub(r'\[[a-z]\]', '', content)
        content = re.sub(r'\[citation needed\]', '', content, flags=re.IGNORECASE)
        content = re.sub(r'\[edit\]', '', content, flags=re.IGNORECASE)
        content = re.sub(r'\[note \d+\]', '', content, flags=re.IGNORECASE)
        
        # Remove "#cite_note-" style references
        content = re.sub(r'#cite_note[^\s]*', '', content)
        content = re.sub(r'#cite_ref[^\s]*', '', content)
        
        # === TABLE CLEANING ===
        # Remove messy markdown table separators and empty cells
        # Tables often look like: | text | |\n|---|---| which is noisy for QA
        
        # Remove table header separator rows: |---|---|---| or | --- | --- |
        content = re.sub(r'\|[\s\-:]+\|[\s\-:|]*\n?', '\n', content)
        
        # Remove empty table cells: | | or |  |
        content = re.sub(r'\|\s*\|', ' ', content)
        
        # Remove standalone pipe characters at start/end of lines
        content = re.sub(r'^\s*\|\s*', '', content, flags=re.MULTILINE)
        content = re.sub(r'\s*\|\s*$', '', content, flags=re.MULTILINE)
        
        # Convert remaining table rows to simple text (remove pipes)
        # But only if the line looks like a table row (starts with |)
        lines = content.split('\n')
        cleaned_lines = []
        for line in lines:
            # If line is a table row, extract content between pipes
            if '|' in line and line.strip().startswith('|'):
                # Extract cell contents, filter empty ones
                cells = [cell.strip() for cell in line.split('|') if cell.strip()]
                if cells:
                    # Join non-empty cells with " - " separator
                    cleaned_lines.append(' - '.join(cells))
            elif '|' in line:
                # Line has pipes but doesn't start with one - likely inline
                # Replace pipes with dashes or remove
                cleaned_lines.append(line.replace('|', ' - ').strip())
            else:
                cleaned_lines.append(line)
        content = '\n'.join(cleaned_lines)
        
        # === WHITESPACE CLEANING ===
        # Remove excessive blank lines (more than 2 consecutive)
        content = re.sub(r'\n{3,}', '\n\n', content)
        
        # Remove excessive spaces (but preserve newlines)
        content = re.sub(r'[ \t]+', ' ', content)
        
        # Remove lines that are just dashes, underscores, or special chars
        content = re.sub(r'^[\s\-_=*]+$', '', content, flags=re.MULTILINE)
        
        # Clean up repeated dashes from table conversion
        content = re.sub(r'(\s*-\s*){2,}', ' - ', content)
        content = re.sub(r'^\s*-\s*$', '', content, flags=re.MULTILINE)
        
        # Remove empty parentheses and brackets
        content = re.sub(r'\(\s*\)', '', content)
        content = re.sub(r'\[\s*\]', '', content)
        
        # Clean up lines (strip trailing spaces)
        lines = [line.rstrip() for line in content.split('\n')]
        
        # Remove lines that are too short to be useful (likely fragments)
        lines = [line for line in lines if len(line) > 2 or line == '']
        
        content = '\n'.join(lines)
        
        # Final cleanup of multiple blank lines
        content = re.sub(r'\n{3,}', '\n\n', content)
        
        # Remove leading/trailing whitespace
        content = content.strip()
        
        return content
    
    def _truncate_at_boundary(self, content: str, max_length: int) -> str:
        """Truncate content at a natural boundary (paragraph or sentence)."""
        if len(content) <= max_length:
            return content
        
        # Try to find a paragraph break near the limit
        truncated = content[:max_length]
        
        # Look for last paragraph break
        last_para = truncated.rfind('\n\n')
        if last_para > max_length * 0.7:  # If we can keep at least 70% of content
            return truncated[:last_para].strip() + "\n\n[Content truncated...]"
        
        # Otherwise, try to break at a sentence
        last_sentence = max(
            truncated.rfind('. '),
            truncated.rfind('? '),
            truncated.rfind('! ')
        )
        if last_sentence > max_length * 0.7:
            return truncated[:last_sentence + 1].strip() + "\n\n[Content truncated...]"
        
        # Last resort: break at word boundary
        last_space = truncated.rfind(' ')
        if last_space > max_length * 0.8:
            return truncated[:last_space].strip() + "...\n\n[Content truncated...]"
        
        return truncated.strip() + "...\n\n[Content truncated...]"


class DeepSeekLLM:
    """
    LLM client for DeepSeek-v3.2 using OpenAI-compatible API.
    
    API Documentation: https://api-docs.deepseek.com/
    - Base URL: https://api.deepseek.com
    - Model: deepseek-chat (DeepSeek-V3.2)
    
    Supports both regular chat completion and function/tool calling.
    """
    
    def __init__(self, api_key: Optional[str] = None, timeout: float = 120.0):
        self.api_key = api_key or os.getenv("OPENAI_API_KEY")
        if not self.api_key:
            raise ValueError("OPENAI_API_KEY (DeepSeek) is required. Set it in .env or pass it directly.")
        
        self.client = OpenAI(
            api_key=self.api_key,
            base_url="https://api.deepseek.com",
            timeout=timeout  # Add timeout to prevent indefinite hangs
        )
        self.model = "deepseek-chat"
    
    def generate(self, messages: list, max_tokens: int = DEFAULT_MAX_TOKENS, temperature: float = DEFAULT_TEMPERATURE) -> str:
        """
        Generate a response from the DeepSeek model.
        
        Args:
            messages: List of message dicts with 'role' and 'content'
            max_tokens: Maximum tokens in the response
            temperature: Sampling temperature (default: 0.3)
            
        Returns:
            Generated response string
        """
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
        
        This method allows the model to decide whether to call a tool or respond directly.
        The returned message object should be appended to the messages list for subsequent calls.
        
        Args:
            messages: List of message dicts with 'role' and 'content'
            tools: List of tool definitions (JSON schemas)
            max_tokens: Maximum tokens in the response
            temperature: Sampling temperature
            tool_choice: "auto" (model decides), "none" (no tools), or specific tool
            
        Returns:
            Tuple of (content, tool_calls, raw_message_dict)
            - content: Text response if no tool call, None if tool called
            - tool_calls: List of tool calls if any, None otherwise
            - raw_message_dict: The raw assistant message to append to history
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
            
            # Add tool_calls to the message if present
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


class SearchAugmentedAgent:
    """
    Multi-step search and reasoning agent for question answering using tool calling.
    
    This agent uses the DeepSeek API's native function/tool calling capability to:
    1. Autonomously decide when to search for information via the web_search tool
    2. Receive tool results as proper tool messages in the conversation history
    3. Decide when to stop searching and provide a final answer via provide_answer tool
    
    The conversation follows the proper tool calling message format:
    - System message with instructions
    - User message with question
    - Assistant message with tool_calls (LLM decides to call web_search)
    - Tool message with search results (role: "tool", tool_call_id, content)
    - Assistant message (either more tool calls or provide_answer)
    - ... repeat until provide_answer is called or max steps reached
    
    Termination Conditions:
    - Agent calls the provide_answer tool
    - Maximum search steps reached (configurable, default: 5)
    """
    
    SYSTEM_PROMPT = """You are a research assistant that answers questions by searching the web.

Your goal is to find accurate, factual answers to questions. You have access to these tools:

1. web_search: Search Google for information. Use concise keyword queries (3-6 words).
2. provide_answer: Provide your final answer when you have enough information.

WORKFLOW:
1. Analyze the question to understand what TYPE of answer is needed (date, name, number, location, etc.)
2. Search for relevant information using web_search
3. Review results and decide if you need more searches or have enough information
4. When confident, use provide_answer with ONLY the core answer (no explanations)

CRITICAL RULES:
- Match answer TYPE to question TYPE (e.g., "when" = date, "who" = name)
- Keep searches focused and concise (3-6 keywords, no quotes)
- Stop searching when you have a clear, direct answer
- Final answer should be ONLY the factual answer (name, date, number, etc.) with NO explanation
- For "who" questions: provide the single most credited person unless multiple are explicitly asked
- For dates: use the specific date format that matches what's being asked"""

    def __init__(
        self,
        search_tool: Optional[SerperSearchTool] = None,
        llm: Optional[DeepSeekLLM] = None,
        max_search_steps: int = MAX_SEARCH_STEPS,
        num_search_results: int = NUM_SEARCH_RESULTS,
        temperature: float = DEFAULT_TEMPERATURE,
        max_tokens: int = DEFAULT_MAX_TOKENS
    ):
        self.search_tool = search_tool or SerperSearchTool()
        self.llm = llm or DeepSeekLLM()
        self.max_search_steps = max_search_steps
        self.num_search_results = num_search_results
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.tools = SEARCH_TOOLS
    
    def _format_search_results(self, results: list[SearchResult]) -> str:
        """Format search results into a readable string for the tool response."""
        if not results:
            return "No search results found."
        
        formatted = []
        for r in results:
            formatted.append(f"[{r.position}] {r.title}\n{r.snippet}\nURL: {r.link}")
        
        return "\n\n".join(formatted)
    
    def _execute_tool(self, tool_name: str, arguments: dict) -> tuple[str, dict]:
        """
        Execute a tool and return the result.
        
        Args:
            tool_name: Name of the tool to execute
            arguments: Tool arguments parsed from LLM response
            
        Returns:
            Tuple of (result_content, metadata_for_trajectory)
        """
        if tool_name == "web_search":
            query = arguments.get("query", "")
            results = self.search_tool.search(query, self.num_search_results)
            formatted = self._format_search_results(results)
            metadata = {
                "action": "search",
                "query": query,
                "num_results": len(results),
                "documents": [{"title": r.title, "snippet": r.snippet, "url": r.link} for r in results]
            }
            return formatted, metadata
        
        elif tool_name == "provide_answer":
            answer = arguments.get("answer", "")
            return answer, {"action": "answer"}
        
        else:
            return f"Unknown tool: {tool_name}", {"action": "error", "tool": tool_name}
    
    def answer_question(self, question: str, print_callback=None) -> tuple[str, AgentTrajectory]:
        """
        Answer a question using multi-step search with proper tool calling.
        
        The conversation maintains proper message history with tool messages:
        - Messages list grows with each interaction
        - Tool results are added as tool messages with tool_call_id
        - LLM sees full conversation context for decision making
        
        Args:
            question: The question to answer
            
        Returns:
            Tuple of (final_answer, trajectory)
        """
        trajectory = AgentTrajectory(question=question)
        
        # Initialize conversation with system prompt and user question
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": self.SYSTEM_PROMPT},
            {"role": "user", "content": f"Question: {question}\n\nPlease search for relevant information and provide an accurate answer."}
        ]
        
        final_answer = ""
        step_number = 0
        iteration_count = 0  # Safety counter for all iterations
        max_iterations = self.max_search_steps * 3  # Allow more iterations than search steps
        answer_provided = False  # Track if provide_answer was called
        
        while step_number < self.max_search_steps and iteration_count < max_iterations:
            iteration_count += 1
            
            # Get LLM response with tool calling
            content, tool_calls, raw_message = self.llm.generate_with_tools(
                messages=messages,
                tools=self.tools,
                max_tokens=self.max_tokens,
                temperature=self.temperature
            )
            
            # Append assistant message to conversation history
            messages.append(raw_message)
            # Real-time print assistant message
            if print_callback:
                print_callback({
                    "type": "assistant",
                    "content": raw_message.get("content", "")
                })
            
            # Check if model wants to call tools
            if not tool_calls:
                # No tool calls - model responded directly (extract as answer)
                if content:
                    final_answer = content.strip()
                break
            
            # Process each tool call
            for tool_call in tool_calls:
                tool_name = tool_call.function.name
                try:
                    arguments = json.loads(tool_call.function.arguments)
                except json.JSONDecodeError:
                    arguments = {}
                # Real-time print tool call
                if print_callback:
                    print_callback({
                        "type": "tool_call",
                        "tool_name": tool_name,
                        "arguments": arguments
                    })
                
                # Execute the tool
                result_content, metadata = self._execute_tool(tool_name, arguments)
                
                # Add tool result as a tool message to conversation history
                tool_message = {
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": result_content
                }
                messages.append(tool_message)
                # Real-time print tool result
                if print_callback:
                    print_callback({
                        "type": "tool_result",
                        "tool_name": tool_name,
                        "result": result_content
                    })
                
                # Record step in trajectory (only for search actions)
                if tool_name == "web_search":
                    step_number += 1
                    step = AgentStep(
                        step_number=step_number,
                        action="search",
                        query=metadata.get("query", ""),
                        num_docs_requested=self.num_search_results,
                        retrieved_documents=metadata.get("documents", []),
                        reasoning=f"Tool call: {tool_name}({arguments})"
                    )
                    trajectory.steps.append(step)
                
                elif tool_name == "provide_answer":
                    final_answer = arguments.get("answer", "")
                    answer_provided = True
                    break
            
            # Check if we got an answer (or if provide_answer was called, even with empty answer)
            if answer_provided or final_answer:
                break
        
        # If no explicit answer via tool, force a final answer extraction
        if not final_answer:
            # Make one final call asking the model to provide an answer based on gathered info
            messages.append({
                "role": "user",
                "content": "Based on the information you've gathered, please provide your final answer now using the provide_answer tool. Give ONLY the core factual answer (name, date, number, etc.) with no explanation."
            })
            
            content, tool_calls, raw_message = self.llm.generate_with_tools(
                messages=messages,
                tools=[ANSWER_TOOL_SCHEMA],  # Only allow the answer tool
                max_tokens=self.max_tokens,
                temperature=self.temperature,
                tool_choice={"type": "function", "function": {"name": "provide_answer"}}
            )
            if print_callback:
                print_callback({
                    "type": "assistant",
                    "content": raw_message.get("content", "")
                })
            
            if tool_calls:
                for tc in tool_calls:
                    if tc.function.name == "provide_answer":
                        try:
                            args = json.loads(tc.function.arguments)
                            final_answer = args.get("answer", "")
                        except json.JSONDecodeError:
                            pass
                        if print_callback:
                            print_callback({
                                "type": "tool_call",
                                "tool_name": "provide_answer",
                                "arguments": args
                            })
                            print_callback({
                                "type": "tool_result",
                                "tool_name": "provide_answer",
                                "result": final_answer
                            })
            
            # Last resort: use content if still no answer
            if not final_answer and content:
                final_answer = content.strip()
        
        trajectory.final_answer = final_answer
        trajectory.total_search_steps = len(trajectory.steps)
        
        return final_answer, trajectory


class BrowsingAugmentedAgent:
    """
    Multi-step search and browsing agent for question answering using tool calling.
    
    This agent uses the DeepSeek API's native function/tool calling capability to:
    1. Autonomously decide when to search (web_search) or browse (browse_webpage)
    2. Receive tool results as proper tool messages in the conversation history
    3. Decide when to stop and provide a final answer via provide_answer tool
    
    The conversation follows the proper tool calling message format:
    - System message with instructions
    - User message with question  
    - Assistant message with tool_calls (LLM decides to call web_search or browse_webpage)
    - Tool message with results (role: "tool", tool_call_id, content)
    - Assistant message (either more tool calls or provide_answer)
    - ... repeat until provide_answer is called or max steps reached
    
    Termination Conditions:
    - Agent calls the provide_answer tool
    - Maximum steps reached (configurable, default: 5)
    """
    
    SYSTEM_PROMPT = """You are a research assistant that answers questions by searching and browsing the web.

Your goal is to find accurate, factual answers to questions. You have access to these tools:

1. web_search: Search Google for information. Use concise keyword queries (3-6 words).
2. browse_webpage: Read the full content of a webpage URL. Use ONLY when snippets are insufficient.
3. provide_answer: Provide your final answer when you have enough information.

CRITICAL 3-STEP ANSWER PROCESS:
Before answering, ALWAYS follow these steps:

STEP 1 - IDENTIFY QUESTION TYPE:
Determine what TYPE of answer the question expects:
- "When/what date" → DATE
- "Who" → NAME(S)
- "Where" → LOCATION
- "What is the name of" → SPECIFIC NAME or TITLE
- "How many" → NUMBER
- "What is the meaning of" → DEFINITION

STEP 2 - EXTRACT MATCHING ANSWER:
Your answer MUST match the expected type from Step 1:
- If the question asks for a NAME/TITLE, give the NAME/TITLE, not a description
- If the question asks for a DATE, give only the DATE
- If the question asks for a NUMBER, give only the NUMBER

STEP 3 - VERIFY PRECISION:
Less is more - give the MINIMUM accurate answer:
- No explanations, context, or elaboration
- No sentences - just the core factual answer

BROWSING DECISION:
- FIRST: Check if search snippets already contain your answer
- ONLY browse when snippets are promising but incomplete
- DO NOT browse if the answer is clearly visible in snippets
- If you have the answer, provide it immediately

WORKFLOW:
1. Start with web_search using focused keywords
2. Check if snippets contain your answer → If yes, use provide_answer immediately
3. Only if needed, use browse_webpage on the most relevant URL
4. Use provide_answer with ONLY the core factual answer

ANSWER FORMAT:
- Match answer TYPE to question TYPE exactly
- Give the SHORTEST correct answer
- NO explanations or qualifiers
- NO full sentences unless the answer itself is a sentence"""

    def __init__(
        self,
        search_tool: Optional[SerperSearchTool] = None,
        browse_tool: Optional[WebBrowsingTool] = None,
        llm: Optional[DeepSeekLLM] = None,
        max_steps: int = MAX_SEARCH_STEPS,
        num_search_results: int = NUM_SEARCH_RESULTS,
        temperature: float = DEFAULT_TEMPERATURE,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        max_content_length: int = MAX_CONTENT_LENGTH
    ):
        self.search_tool = search_tool or SerperSearchTool()
        self.browse_tool = browse_tool or WebBrowsingTool(max_content_length=max_content_length)
        self.llm = llm or DeepSeekLLM()
        self.max_steps = max_steps
        self.num_search_results = num_search_results
        self.temperature = temperature
        self.max_tokens = max_tokens
        self.tools = BROWSE_TOOLS
    
    def _format_search_results(self, results: list[SearchResult]) -> str:
        """Format search results into a readable string for the tool response."""
        if not results:
            return "No search results found."
        
        formatted = []
        for r in results:
            formatted.append(f"[{r.position}] {r.title}\n{r.snippet}\nURL: {r.link}")
        
        return "\n\n".join(formatted)
    
    def _format_browse_result(self, result: BrowseResult) -> str:
        """Format browse result into a readable string for the tool response."""
        if not result.success:
            return f"Failed to browse {result.url}: {result.error}"
        
        parts = []
        if result.title:
            parts.append(f"Title: {result.title}")
        parts.append(f"URL: {result.url}")
        parts.append("")
        parts.append("Content:")
        parts.append(result.content)
        
        return "\n".join(parts)
    
    def _execute_tool(self, tool_name: str, arguments: dict) -> tuple[str, dict]:
        """
        Execute a tool and return the result.
        
        Args:
            tool_name: Name of the tool to execute
            arguments: Tool arguments parsed from LLM response
            
        Returns:
            Tuple of (result_content, metadata_for_trajectory)
        """
        if tool_name == "web_search":
            query = arguments.get("query", "")
            results = self.search_tool.search(query, self.num_search_results)
            formatted = self._format_search_results(results)
            
            # Collect URLs for reference
            urls = [r.link for r in results if r.link]
            
            metadata = {
                "action": "search",
                "query": query,
                "num_results": len(results),
                "documents": [{"title": r.title, "snippet": r.snippet, "url": r.link} for r in results],
                "urls": urls
            }
            return formatted, metadata
        
        elif tool_name == "browse_webpage":
            url = arguments.get("url", "")
            result = self.browse_tool.browse(url)
            formatted = self._format_browse_result(result)
            metadata = {
                "action": "browse",
                "url": url,
                "title": result.title,
                "success": result.success,
                "error": result.error,
                "content_preview": result.content[:500] if result.content else ""
            }
            return formatted, metadata
        
        elif tool_name == "provide_answer":
            answer = arguments.get("answer", "")
            return answer, {"action": "answer"}
        
        else:
            return f"Unknown tool: {tool_name}", {"action": "error", "tool": tool_name}
    
    def answer_question(self, question: str, print_callback=None) -> tuple[str, AgentTrajectory]:
        """
        Answer a question using multi-step search and browsing with proper tool calling.
        
        The conversation maintains proper message history with tool messages:
        - Messages list grows with each interaction
        - Tool results are added as tool messages with tool_call_id
        - LLM sees full conversation context for decision making
        
        Args:
            question: The question to answer
            
        Returns:
            Tuple of (final_answer, trajectory)
        """
        trajectory = AgentTrajectory(question=question)
        
        # Initialize conversation with system prompt and user question
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": self.SYSTEM_PROMPT},
            {"role": "user", "content": f"Question: {question}\n\nPlease search for relevant information and provide an accurate answer."}
        ]
        
        final_answer = ""
        step_number = 0
        iteration_count = 0  # Safety counter for all iterations
        max_iterations = self.max_steps * 3  # Allow more iterations than action steps
        answer_provided = False  # Track if provide_answer was called
        
        while step_number < self.max_steps and iteration_count < max_iterations:
            iteration_count += 1
            
            # Get LLM response with tool calling
            content, tool_calls, raw_message = self.llm.generate_with_tools(
                messages=messages,
                tools=self.tools,
                max_tokens=self.max_tokens,
                temperature=self.temperature
            )
            
            # Append assistant message to conversation history
            messages.append(raw_message)
            # Real-time print assistant message
            if print_callback:
                print_callback({
                    "type": "assistant",
                    "content": raw_message.get("content", "")
                })
            
            # Check if model wants to call tools
            if not tool_calls:
                # No tool calls - model responded directly (extract as answer)
                if content:
                    final_answer = content.strip()
                break
            
            # Process each tool call
            for tool_call in tool_calls:
                tool_name = tool_call.function.name
                try:
                    arguments = json.loads(tool_call.function.arguments)
                except json.JSONDecodeError:
                    arguments = {}
                # Real-time print tool call
                if print_callback:
                    print_callback({
                        "type": "tool_call",
                        "tool_name": tool_name,
                        "arguments": arguments
                    })
                
                # Execute the tool
                result_content, metadata = self._execute_tool(tool_name, arguments)
                
                # Add tool result as a tool message to conversation history
                tool_message = {
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": result_content
                }
                messages.append(tool_message)
                # Real-time print tool result
                if print_callback:
                    print_callback({
                        "type": "tool_result",
                        "tool_name": tool_name,
                        "result": result_content
                    })
                
                # Record step in trajectory
                if tool_name == "web_search":
                    step_number += 1
                    step = AgentStep(
                        step_number=step_number,
                        action="search",
                        query=metadata.get("query", ""),
                        num_docs_requested=self.num_search_results,
                        retrieved_documents=metadata.get("documents", []),
                        reasoning=f"Tool call: {tool_name}({arguments})"
                    )
                    trajectory.steps.append(step)
                
                elif tool_name == "browse_webpage":
                    step_number += 1
                    step = AgentStep(
                        step_number=step_number,
                        action="browse",
                        url=metadata.get("url", ""),
                        browsed_content=metadata.get("content_preview", ""),
                        retrieved_documents=[{
                            "title": metadata.get("title", ""),
                            "url": metadata.get("url", ""),
                            "success": metadata.get("success", False),
                            "error": metadata.get("error", "")
                        }],
                        reasoning=f"Tool call: {tool_name}({arguments})"
                    )
                    trajectory.steps.append(step)
                
                elif tool_name == "provide_answer":
                    final_answer = arguments.get("answer", "")
                    answer_provided = True
                    break
            
            # Check if we got an answer (or if provide_answer was called, even with empty answer)
            if answer_provided or final_answer:
                break
        
        # If no explicit answer via tool, force a final answer extraction
        if not final_answer:
            # Make one final call asking the model to provide an answer based on gathered info
            messages.append({
                "role": "user",
                "content": "Based on the information you've gathered, please provide your final answer now using the provide_answer tool. Give ONLY the core factual answer (name, date, number, etc.) with no explanation."
            })
            
            content, tool_calls, raw_message = self.llm.generate_with_tools(
                messages=messages,
                tools=[ANSWER_TOOL_SCHEMA],  # Only allow the answer tool
                max_tokens=self.max_tokens,
                temperature=self.temperature,
                tool_choice={"type": "function", "function": {"name": "provide_answer"}}
            )
            if print_callback:
                print_callback({
                    "type": "assistant",
                    "content": raw_message.get("content", "")
                })
            
            if tool_calls:
                for tc in tool_calls:
                    if tc.function.name == "provide_answer":
                        try:
                            args = json.loads(tc.function.arguments)
                            final_answer = args.get("answer", "")
                        except json.JSONDecodeError:
                            pass
                        if print_callback:
                            print_callback({
                                "type": "tool_call",
                                "tool_name": "provide_answer",
                                "arguments": args
                            })
                            print_callback({
                                "type": "tool_result",
                                "tool_name": "provide_answer",
                                "result": final_answer
                            })
            
            # Last resort: use content if still no answer
            if not final_answer and content:
                final_answer = content.strip()
        
        trajectory.final_answer = final_answer
        trajectory.total_search_steps = len(trajectory.steps)
        
        return final_answer, trajectory


class BaselineAgent:
    """
    Baseline agent that answers questions without search (direct LLM response).
    """
    
    def __init__(self, llm: Optional[DeepSeekLLM] = None, temperature: float = DEFAULT_TEMPERATURE, max_tokens: int = DEFAULT_MAX_TOKENS):
        self.llm = llm or DeepSeekLLM()
        self.temperature = temperature
        self.max_tokens = max_tokens
    
    def answer_question(self, question: str) -> str:
        """
        Answer a question directly using the LLM without search.
        
        Args:
            question: The question to answer
            
        Returns:
            The answer string
        """
        prompt = f"""Answer the following question with the most specific, factual answer.

Question: {question}

Instructions:
1. Extract ONLY the core answer (name, place, date, number, etc.)
2. For names: Provide first+last name or last name only as appropriate
3. For geographic answers: Use the PRIMARY location only
4. For multiple answers: List each on a new line
5. For category answers: Use the EXACT category term
6. For dates: Use the most specific format available
7. Never add context, explanation, or conjunctions
8. If uncertain about exact format, provide the most factual variant

Answer:"""

        messages = [
            {"role": "system", "content": "You are a factual QA assistant optimized for exact-match scoring. Provide the most direct, core answer without elaboration."},
            {"role": "user", "content": prompt}
        ]
        
        return self.llm.generate(messages, max_tokens=self.max_tokens, temperature=self.temperature)


def load_dataset(filepath: str) -> list[dict]:
    """Load the Natural Questions dataset from JSONL file."""
    data = []
    with open(filepath, "r", encoding="utf-8") as f:
        for line in f:
            data.append(json.loads(line.strip()))
    return data


def save_predictions(predictions: list[dict], filepath: str):
    """Save predictions to a JSONL file."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, "w", encoding="utf-8") as f:
        for pred in predictions:
            f.write(json.dumps(pred, ensure_ascii=False) + "\n")


def save_trajectories(trajectories: list[dict], filepath: str):
    """Save agent trajectories to a JSONL file."""
    os.makedirs(os.path.dirname(filepath), exist_ok=True)
    with open(filepath, "w", encoding="utf-8") as f:
        for traj in trajectories:
            f.write(json.dumps(traj, ensure_ascii=False) + "\n")


def run_baseline_evaluation(
    dataset_path: str,
    output_path: str,
    temperature: float = DEFAULT_TEMPERATURE,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    max_workers: int = DEFAULT_MAX_WORKERS
):
    """
    Run baseline evaluation (no search) on the dataset with concurrent processing.
    
    Args:
        dataset_path: Path to the input JSONL dataset
        output_path: Path to save predictions
        temperature: LLM sampling temperature
        max_tokens: Maximum tokens for LLM responses
        max_workers: Maximum number of concurrent workers
    """
    print("Loading dataset...")
    dataset = load_dataset(dataset_path)
    
    print(f"Initializing baseline agent (no search, temperature={temperature}, max_tokens={max_tokens}, workers={max_workers})...")
    agent = BaselineAgent(temperature=temperature, max_tokens=max_tokens)
    
    def process_item(item):
        question = item["question"]
        answers = item["answers"]
        llm_response = agent.answer_question(question)
        return {
            "id": item["id"],
            "question": question,
            "answers": answers,
            "llm_response": llm_response
        }
    
    predictions = []
    print(f"Running baseline evaluation on {len(dataset)} questions with {max_workers} workers...")
    
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(process_item, item): item["id"] for item in dataset}
        for future in tqdm(as_completed(futures), total=len(futures), desc="Processing questions"):
            predictions.append(future.result())
    
    # Sort by id to maintain order
    predictions.sort(key=lambda x: x["id"])
    
    # Save predictions
    save_predictions(predictions, output_path)
    print(f"Predictions saved to {output_path}")


def run_search_evaluation(
    dataset_path: str,
    predictions_path: str,
    trajectories_path: str,
    max_search_steps: int = MAX_SEARCH_STEPS,
    num_search_results: int = NUM_SEARCH_RESULTS,
    temperature: float = DEFAULT_TEMPERATURE,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    max_workers: int = DEFAULT_MAX_WORKERS
):
    """
    Run search-augmented evaluation on the dataset with concurrent processing.
    
    Args:
        dataset_path: Path to the input JSONL dataset
        predictions_path: Path to save predictions
        trajectories_path: Path to save trajectories
        max_search_steps: Maximum number of search steps per question
        num_search_results: Number of search results per query
        temperature: LLM sampling temperature
        max_tokens: Maximum tokens for LLM responses
        max_workers: Maximum number of concurrent workers
    """
    print("Loading dataset...")
    dataset = load_dataset(dataset_path)
    
    print(f"Initializing search-augmented agent (max_steps={max_search_steps}, num_results={num_search_results}, temperature={temperature}, max_tokens={max_tokens}, workers={max_workers})...")
    
    def process_item(item):
        # Each thread gets its own agent instance to avoid shared state issues
        agent = SearchAugmentedAgent(
            max_search_steps=max_search_steps,
            num_search_results=num_search_results,
            temperature=temperature,
            max_tokens=max_tokens
        )
        question = item["question"]
        answers = item["answers"]
        
        llm_response, trajectory = agent.answer_question(question)
        
        prediction = {
            "id": item["id"],
            "question": question,
            "answers": answers,
            "llm_response": llm_response
        }
        
        traj_dict = {
            "id": item["id"],
            "question": question,
            "ground_truths": answers,
            "trajectory": {
                "question": trajectory.question,
                "steps": [
                    {
                        "step_number": s.step_number,
                        "action": s.action,
                        "query": s.query,
                        "num_docs_requested": s.num_docs_requested,
                        "retrieved_documents": s.retrieved_documents
                    }
                    for s in trajectory.steps
                ],
                "final_answer": trajectory.final_answer,
                "total_search_steps": trajectory.total_search_steps
            }
        }
        return prediction, traj_dict
    
    predictions = []
    trajectories = []
    
    print(f"Running search evaluation on {len(dataset)} questions with {max_workers} workers...")
    
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(process_item, item): item["id"] for item in dataset}
        for future in tqdm(as_completed(futures), total=len(futures), desc="Processing questions"):
            prediction, traj_dict = future.result()
            predictions.append(prediction)
            trajectories.append(traj_dict)
    
    # Sort by id to maintain order
    predictions.sort(key=lambda x: x["id"])
    trajectories.sort(key=lambda x: x["id"])
    
    # Save predictions and trajectories
    save_predictions(predictions, predictions_path)
    save_trajectories(trajectories, trajectories_path)
    
    print(f"Predictions saved to {predictions_path}")
    print(f"Trajectories saved to {trajectories_path}")


def run_browse_evaluation(
    dataset_path: str,
    predictions_path: str,
    trajectories_path: str,
    max_steps: int = MAX_SEARCH_STEPS,
    num_search_results: int = NUM_SEARCH_RESULTS,
    temperature: float = DEFAULT_TEMPERATURE,
    max_tokens: int = DEFAULT_MAX_TOKENS,
    max_workers: int = DEFAULT_MAX_WORKERS,
    max_content_length: int = MAX_CONTENT_LENGTH
):
    """
    Run browsing-augmented evaluation on the dataset with concurrent processing.
    
    This evaluation uses the BrowsingAugmentedAgent which can both search and
    browse full web pages for detailed information.
    
    Args:
        dataset_path: Path to the input JSONL dataset
        predictions_path: Path to save predictions
        trajectories_path: Path to save trajectories
        max_steps: Maximum number of steps (search + browse) per question
        num_search_results: Number of search results per query
        temperature: LLM sampling temperature
        max_tokens: Maximum tokens for LLM responses
        max_workers: Maximum number of concurrent workers
        max_content_length: Maximum characters to extract from web pages
    """
    print("Loading dataset...")
    dataset = load_dataset(dataset_path)
    
    print(f"Initializing browsing-augmented agent (max_steps={max_steps}, num_results={num_search_results}, temperature={temperature}, max_tokens={max_tokens}, max_content={max_content_length}, workers={max_workers})...")
    
    def process_item(item):
        # Each thread gets its own agent instance to avoid shared state issues
        agent = BrowsingAugmentedAgent(
            max_steps=max_steps,
            num_search_results=num_search_results,
            temperature=temperature,
            max_tokens=max_tokens,
            max_content_length=max_content_length
        )
        question = item["question"]
        answers = item["answers"]
        
        llm_response, trajectory = agent.answer_question(question)
        
        prediction = {
            "id": item["id"],
            "question": question,
            "answers": answers,
            "llm_response": llm_response
        }
        
        traj_dict = {
            "id": item["id"],
            "question": question,
            "ground_truths": answers,
            "trajectory": {
                "question": trajectory.question,
                "steps": [
                    {
                        "step_number": s.step_number,
                        "action": s.action,
                        "query": s.query,
                        "url": s.url,
                        "num_docs_requested": s.num_docs_requested,
                        "retrieved_documents": s.retrieved_documents,
                        "browsed_content": s.browsed_content[:500] if s.browsed_content else ""  # Truncate for storage
                    }
                    for s in trajectory.steps
                ],
                "final_answer": trajectory.final_answer,
                "total_search_steps": trajectory.total_search_steps
            }
        }
        return prediction, traj_dict
    
    predictions = []
    trajectories = []
    
    print(f"Running browse evaluation on {len(dataset)} questions with {max_workers} workers...")
    
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {executor.submit(process_item, item): item["id"] for item in dataset}
        for future in tqdm(as_completed(futures), total=len(futures), desc="Processing questions"):
            prediction, traj_dict = future.result()
            predictions.append(prediction)
            trajectories.append(traj_dict)
    
    # Sort by id to maintain order
    predictions.sort(key=lambda x: x["id"])
    trajectories.sort(key=lambda x: x["id"])
    
    # Save predictions and trajectories
    save_predictions(predictions, predictions_path)
    save_trajectories(trajectories, trajectories_path)
    
    print(f"Predictions saved to {predictions_path}")
    print(f"Trajectories saved to {trajectories_path}")


def main():
    """Main entry point for the agent."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Search-Augmented LLM Agent for QA")
    parser.add_argument(
        "--mode",
        type=str,
        choices=["baseline", "search", "browse", "demo", "demo-browse"],
        default="demo",
        help="Mode to run: 'baseline' (no search), 'search' (search only), 'browse' (search + browse), 'demo' (single question with search), 'demo-browse' (single question with search + browse)"
    )
    parser.add_argument(
        "--dataset",
        type=str,
        default="data/nq_test_100.jsonl",
        help="Path to the dataset file"
    )
    parser.add_argument(
        "--max-steps",
        type=int,
        default=MAX_SEARCH_STEPS,
        help=f"Maximum number of steps (default: {MAX_SEARCH_STEPS})"
    )
    parser.add_argument(
        "--num-results",
        type=int,
        default=NUM_SEARCH_RESULTS,
        help=f"Number of search results per query (default: {NUM_SEARCH_RESULTS})"
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=DEFAULT_TEMPERATURE,
        help=f"LLM sampling temperature (default: {DEFAULT_TEMPERATURE}). Lower=more deterministic, higher=more creative"
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=DEFAULT_MAX_TOKENS,
        help=f"Maximum tokens for LLM responses (default: {DEFAULT_MAX_TOKENS}). Lower=shorter answers, higher=longer answers"
    )
    parser.add_argument(
        "--max-workers",
        type=int,
        default=DEFAULT_MAX_WORKERS,
        help=f"Maximum number of concurrent workers (default: {DEFAULT_MAX_WORKERS}). Higher=faster but more API load"
    )
    parser.add_argument(
        "--max-content-length",
        type=int,
        default=MAX_CONTENT_LENGTH,
        help=f"Maximum characters to extract from web pages (default: {MAX_CONTENT_LENGTH}). Only used in browse mode"
    )
    
    args = parser.parse_args()
    
    def print_callback(event):
        if event["type"] == "tool_call" and event["tool_name"] == "provide_answer" \
        or event["type"] == "tool_result" and event["tool_name"] == "provide_answer":
            # Suppress printing provide_answer tool calls
            return
        
        if event["type"] == "assistant":
            print(f"\nAssistant: {event['content'].strip()}")
        elif event["type"] == "tool_call":
            print(f"\nTool Call: {event['tool_name']}\nArguments: {json.dumps(event['arguments'], ensure_ascii=False)}")
        elif event["type"] == "tool_result":
            print(f"\nTool Result ({event['tool_name']}):\n{event['result']}")
    
    if args.mode == "demo":
        print("=" * 60)
        print("SEARCH-AUGMENTED AGENT DEMO (Interactive)")
        print("=" * 60)
        print(f"Max Steps: {args.max_steps}, Num Results: {args.num_results}")
        print(f"Temperature: {args.temperature}, Max Tokens: {args.max_tokens}")
        agent = SearchAugmentedAgent(
            max_search_steps=args.max_steps,
            num_search_results=args.num_results,
            temperature=args.temperature,
            max_tokens=args.max_tokens
        )
        
        while True:
            question = input("\nEnter your question (or 'q' to quit): ").strip()
            if question.lower() == "q":
                print("Exiting demo mode.")
                break
            if not question:
                continue
            print(f"\nQuestion: {question}")
            answer, _ = agent.answer_question(question, print_callback=print_callback)
            print(f"\n{'=' * 60}")
            print(f"Final Answer: {answer}")
            print("=" * 60)
    
    elif args.mode == "demo-browse":
        print("=" * 60)
        print("BROWSING-AUGMENTED AGENT DEMO (Interactive)")
        print("=" * 60)
        print(f"Max Steps: {args.max_steps}, Num Results: {args.num_results}")
        print(f"Temperature: {args.temperature}, Max Tokens: {args.max_tokens}")
        print(f"Max Content Length: {args.max_content_length}")
        agent = BrowsingAugmentedAgent(
            max_steps=args.max_steps,
            num_search_results=args.num_results,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            max_content_length=args.max_content_length
        )
        
        while True:
            question = input("\nEnter your question (or 'q' to quit): ").strip()
            if question.lower() == "q":
                print("Exiting demo-browse mode.")
                break
            if not question:
                continue
            print(f"\nQuestion: {question}")
            answer, _ = agent.answer_question(question, print_callback=print_callback)
            print(f"\n{'=' * 60}")
            print(f"Final Answer: {answer}")
            print("=" * 60)
        
    elif args.mode == "baseline":
        run_baseline_evaluation(
            dataset_path=args.dataset,
            output_path="results/predictions_nosearch.jsonl",
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            max_workers=args.max_workers
        )
        
    elif args.mode == "search":
        run_search_evaluation(
            dataset_path=args.dataset,
            predictions_path="results/predictions_search.jsonl",
            trajectories_path="results/agent_trajectories.jsonl",
            max_search_steps=args.max_steps,
            num_search_results=args.num_results,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            max_workers=args.max_workers
        )
    
    elif args.mode == "browse":
        run_browse_evaluation(
            dataset_path=args.dataset,
            predictions_path="results/predictions_browse.jsonl",
            trajectories_path="results/agent_trajectories_browse.jsonl",
            max_steps=args.max_steps,
            num_search_results=args.num_results,
            temperature=args.temperature,
            max_tokens=args.max_tokens,
            max_workers=args.max_workers,
            max_content_length=args.max_content_length
        )


if __name__ == "__main__":
    main()
