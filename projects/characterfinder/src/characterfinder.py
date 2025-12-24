"""
Rick & Morty Character Finder Agent

A production-ready LangGraph application that searches for Rick and Morty characters
using the Rick and Morty API with heuristic query parsing and FastAPI integration.

The agent parses natural language queries to extract character attributes (name, status,
gender, species) and searches the Rick and Morty API with comprehensive error handling
and retry logic.

Usage:
    uv run python 03/characterfinder.py
    uv run python 03/characterfinder.py --host 0.0.0.0 --port 8000
    uv run python 03/characterfinder.py --reload  # Development mode

API Endpoints:
    POST /agent/character-finder - Search for Rick & Morty characters
    GET /health - Server health check
    GET / - API documentation (redirect to /docs)

Example Queries:
    - "Who is Birdperson?"
    - "Find all alive human characters"
    - "Show me dead aliens"
    - "Rick"

Testing with curl:
    # Simple query
    curl -X POST http://localhost:8000/agent/character-finder \
      -H "Content-Type: application/json" \
      -d '{"query": "Who is Birdperson?"}'

    # With filters
    curl -X POST http://localhost:8000/agent/character-finder \
      -H "Content-Type: application/json" \
      -d '{"query": "alive human", "limit": 5}'

    # Multiple filters
    curl -X POST http://localhost:8000/agent/character-finder \
      -H "Content-Type: application/json" \
      -d '{"query": "dead aliens", "limit": 10}'

    # Health check
    curl http://localhost:8000/health

    # View API documentation
    open http://localhost:8000/docs
"""

from typing import TypedDict, Optional, Dict, List, Any
import argparse
import time
import uuid
import logging
import re

import requests
from pydantic import BaseModel, Field
from fastapi import FastAPI, HTTPException
from fastapi.responses import RedirectResponse
from contextlib import asynccontextmanager
import uvicorn
from langgraph.graph import StateGraph, END
from langgraph.graph.state import CompiledStateGraph


# ============================================================================
# Logging Configuration
# ============================================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(levelname)s - [%(name)s] %(message)s",
    datefmt="%Y-%m-%d %H:%M:%S"
)
logger = logging.getLogger("characterfinder")


# ============================================================================
# Constants
# ============================================================================

# Rick & Morty API Configuration
RM_API_BASE_URL = "https://rickandmortyapi.com/api"
RM_API_CHARACTER_ENDPOINT = "/character"
RM_API_TIMEOUT = 10  # seconds

# Retry Configuration
MAX_RETRIES = 3
RETRY_BASE_DELAY = 1.0  # seconds (exponential backoff: 1s, 2s, 4s)
RETRYABLE_STATUS_CODES = {429, 500, 502, 503, 504}

# Default Values
DEFAULT_HOST = "0.0.0.0"
DEFAULT_PORT = 8000
DEFAULT_LIMIT = 10
DEFAULT_INCLUDE_EPISODES = False

# Query Parsing Keywords
STATUS_KEYWORDS = {"alive", "dead", "unknown"}
GENDER_KEYWORDS = {"male", "female", "genderless", "unknown"}
SPECIES_KEYWORDS = {"human", "alien", "humanoid", "robot", "animal", "cronenberg", "mythological"}

# Logging Messages
LOG_STATE_RECEIVED = "State received"
LOG_UPDATED_STATE = "Updated state"


# ============================================================================
# Pydantic Models (Request/Response)
# ============================================================================


class CharacterFinderRequest(BaseModel):
    """Request model for the character finder endpoint.

    Attributes:
        query: Natural language query to search for characters.
        limit: Maximum number of results to return (1-100).
        include_episodes: Whether to include episode information in results.
    """
    query: str = Field(
        ...,
        min_length=1,
        max_length=500,
        description="Natural language query to search for characters",
        examples=["Who is Birdperson?", "Find alive human characters", "Rick"]
    )
    limit: int = Field(
        default=DEFAULT_LIMIT,
        ge=1,
        le=100,
        description="Maximum number of results to return"
    )
    include_episodes: bool = Field(
        default=DEFAULT_INCLUDE_EPISODES,
        description="Whether to include episode information in results"
    )


class CharacterResult(BaseModel):
    """Model for a single character result.

    Attributes:
        id: Unique character ID from the API.
        name: Character name.
        status: Character status (Alive, Dead, unknown).
        species: Character species.
        type: Character type/subspecies.
        gender: Character gender.
        origin: Character's origin location name.
        location: Character's current location name.
        image: URL to character image.
        episode_count: Number of episodes the character appears in.
        episodes: List of episode URLs (if include_episodes is True).
    """
    id: int
    name: str
    status: str
    species: str
    type: str
    gender: str
    origin: str
    location: str
    image: str
    episode_count: int
    episodes: Optional[List[str]] = None


class CharacterFinderResponse(BaseModel):
    """Response model for the character finder endpoint.

    Attributes:
        trace_id: Unique identifier for request tracing.
        query: Original query string.
        parsed_filters: Filters extracted from the query.
        count: Number of results returned.
        total_available: Total number of matching characters in the API.
        results: List of character results.
        warnings: List of warning messages.
    """
    trace_id: str
    query: str
    parsed_filters: Dict[str, Optional[str]]
    count: int
    total_available: int
    results: List[CharacterResult]
    warnings: List[str] = Field(default_factory=list)


class HealthResponse(BaseModel):
    """Response model for health check endpoint.

    Attributes:
        status: Current health status.
        service: Service name.
        version: Service version.
    """
    status: str
    service: str
    version: str = "1.0.0"


# ============================================================================
# State Schema (LangGraph)
# ============================================================================


class CharacterFinderState(TypedDict, total=False):
    """State schema for the character finder workflow.

    Attributes:
        trace_id: Unique identifier for request tracing and logging.
        query: Original natural language query from user.
        limit: Maximum number of results to return.
        include_episodes: Whether to include episode information.
        parsed_name: Extracted character name from query.
        parsed_status: Extracted status filter (alive/dead/unknown).
        parsed_gender: Extracted gender filter.
        parsed_species: Extracted species filter.
        parse_confidence: Confidence score for query parsing (0.0-1.0).
        api_response: Raw response from Rick & Morty API.
        api_error: Error message if API call failed.
        total_available: Total number of matching characters in API.
        normalized_results: List of normalized character dictionaries.
        final_results: Final list of character results after applying limit.
        warnings: List of warning messages to include in response.
    """
    trace_id: str
    query: str
    limit: int
    include_episodes: bool
    parsed_name: Optional[str]
    parsed_status: Optional[str]
    parsed_gender: Optional[str]
    parsed_species: Optional[str]
    parse_confidence: float
    api_response: Optional[Dict[str, Any]]
    api_error: Optional[str]
    total_available: int
    normalized_results: List[Dict[str, Any]]
    final_results: List[Dict[str, Any]]
    warnings: List[str]


# ============================================================================
# Workflow Node Functions
# ============================================================================


def init_state(state: CharacterFinderState) -> CharacterFinderState:
    """Initialize state with trace ID and default values.

    Generates a unique trace ID for request tracking and sets default values
    for limit and include_episodes if not provided.

    Args:
        state: Current workflow state containing initial query.

    Returns:
        Updated state with trace_id and defaults populated.
    """
    trace_id = str(uuid.uuid4())[:8]
    logger.info(f"[{trace_id}] Initializing state")
    logger.debug(f"[{trace_id}] {LOG_STATE_RECEIVED}: {state}")

    # Set trace ID
    state["trace_id"] = trace_id

    # Set defaults if not provided
    if "limit" not in state or state.get("limit") is None:
        state["limit"] = DEFAULT_LIMIT

    if "include_episodes" not in state or state.get("include_episodes") is None:
        state["include_episodes"] = DEFAULT_INCLUDE_EPISODES

    # Initialize all required fields with defaults to ensure type safety
    state["warnings"] = []
    state["normalized_results"] = []
    state["final_results"] = []
    state["total_available"] = 0
    state["parsed_name"] = None
    state["parsed_status"] = None
    state["parsed_gender"] = None
    state["parsed_species"] = None
    state["parse_confidence"] = 0.0
    state["api_response"] = None
    state["api_error"] = None

    logger.info(f"[{trace_id}] State initialized with limit={state['limit']}, "
                f"include_episodes={state['include_episodes']}")
    logger.debug(f"[{trace_id}] {LOG_UPDATED_STATE}: {state}")

    return state


def _extract_name_from_query(query: str, query_lower: str, trace_id: str) -> tuple[Optional[str], float]:
    """Extract character name from query using various patterns.

    Args:
        query: Original query string (preserves capitalization).
        query_lower: Lowercase version of query.
        trace_id: Request trace ID for logging.

    Returns:
        Tuple of (extracted_name, confidence_boost).
    """
    filter_words = STATUS_KEYWORDS | GENDER_KEYWORDS | SPECIES_KEYWORDS | {
        "all", "the", "characters", "character", "a", "an", "some", "any"
    }

    # Pattern 1: "Who is X?" or "Who's X?"
    who_is_pattern = re.search(r"who(?:'s| is)\s+([a-zA-Z\s\-']+)(?:\?|$)", query_lower)
    if who_is_pattern:
        name = who_is_pattern.group(1).strip()
        logger.debug(f"[{trace_id}] Found name via 'Who is' pattern: {name}")
        return name, 0.3

    # Pattern 2: "Find X" or "Search for X" or "Show me X"
    find_pattern = re.search(
        r"(?:find|search for|show me|get|look for)\s+([a-zA-Z\s\-']+)(?:\?|$|,|\.|!)",
        query_lower
    )
    if find_pattern:
        potential_name = find_pattern.group(1).strip()
        words = potential_name.split()
        name_words = [w for w in words if w.lower() not in filter_words]
        if name_words:
            name = " ".join(name_words)
            logger.debug(f"[{trace_id}] Found name via 'Find' pattern: {name}")
            return name, 0.2

    # Pattern 3: Capitalized proper nouns
    proper_nouns = re.findall(r'\b([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)\b', query)
    if proper_nouns:
        name = proper_nouns[0]
        logger.debug(f"[{trace_id}] Found name via proper noun: {name}")
        return name, 0.1

    # Pattern 4: Short phrase treated as name
    if len(query.split()) <= 3:
        words = query.split()
        name_words = [w for w in words if w.lower() not in filter_words]
        if name_words:
            name = " ".join(name_words)
            logger.debug(f"[{trace_id}] Using remaining words as name: {name}")
            return name, 0.1

    return None, 0.0


def _extract_status_from_query(query_lower: str, trace_id: str) -> tuple[Optional[str], float]:
    """Extract character status from query.

    Args:
        query_lower: Lowercase query string.
        trace_id: Request trace ID for logging.

    Returns:
        Tuple of (extracted_status, confidence_boost).
    """
    for keyword in STATUS_KEYWORDS:
        if keyword in query_lower:
            status = keyword.capitalize() if keyword != "unknown" else "unknown"
            logger.debug(f"[{trace_id}] Found status: {status}")
            return status, 0.2
    return None, 0.0


def _extract_gender_from_query(query_lower: str, trace_id: str) -> tuple[Optional[str], float]:
    """Extract character gender from query.

    Args:
        query_lower: Lowercase query string.
        trace_id: Request trace ID for logging.

    Returns:
        Tuple of (extracted_gender, confidence_boost).
    """
    for keyword in GENDER_KEYWORDS:
        if keyword in query_lower and keyword not in {"unknown"}:
            gender = keyword.capitalize() if keyword != "genderless" else "Genderless"
            logger.debug(f"[{trace_id}] Found gender: {gender}")
            return gender, 0.2
    return None, 0.0


def _extract_species_from_query(query_lower: str, trace_id: str) -> tuple[Optional[str], float]:
    """Extract character species from query.

    Args:
        query_lower: Lowercase query string.
        trace_id: Request trace ID for logging.

    Returns:
        Tuple of (extracted_species, confidence_boost).
    """
    for keyword in SPECIES_KEYWORDS:
        if keyword in query_lower:
            species = keyword.capitalize()
            logger.debug(f"[{trace_id}] Found species: {species}")
            return species, 0.2
    return None, 0.0


def parse_query(state: CharacterFinderState) -> CharacterFinderState:
    """Parse natural language query to extract search filters.

    Uses heuristic rules to extract:
    - Name: From "Who is X?" pattern or proper nouns
    - Status: Keywords like "alive", "dead", "unknown"
    - Gender: Keywords like "male", "female", "genderless"
    - Species: Keywords like "human", "alien"

    Calculates a confidence score based on the number of successful extractions.

    Args:
        state: Current workflow state containing the query.

    Returns:
        Updated state with parsed filters and confidence score.
    """
    trace_id = state.get("trace_id", "unknown")
    query = state.get("query", "")
    logger.info(f"[{trace_id}] Parsing query: '{query}'")

    query_lower = query.lower().strip()
    confidence = 0.0

    # Extract attributes using helper functions
    name, name_conf = _extract_name_from_query(query, query_lower, trace_id)
    status, status_conf = _extract_status_from_query(query_lower, trace_id)
    gender, gender_conf = _extract_gender_from_query(query_lower, trace_id)
    species, species_conf = _extract_species_from_query(query_lower, trace_id)

    # Calculate total confidence
    confidence = min(name_conf + status_conf + gender_conf + species_conf, 1.0)

    # Update state
    state["parsed_name"] = name.title() if name else None
    state["parsed_status"] = status
    state["parsed_gender"] = gender
    state["parsed_species"] = species
    state["parse_confidence"] = confidence

    # Add warning if low confidence
    if confidence < 0.2 and not state.get("parsed_name"):
        warnings = state.get("warnings", [])
        warnings.append(
            "Low confidence in query parsing. Consider using more specific terms."
        )
        state["warnings"] = warnings

    logger.info(
        f"[{trace_id}] Parsed query - name: {state['parsed_name']}, "
        f"status: {state['parsed_status']}, gender: {state['parsed_gender']}, "
        f"species: {state['parsed_species']}, confidence: {confidence:.2f}"
    )
    logger.debug(f"[{trace_id}] {LOG_UPDATED_STATE}: {state}")

    return state


def _make_api_request_with_retry(
    url: str,
    params: Optional[Dict[str, str]],
    trace_id: str
) -> Optional[Dict[str, Any]]:
    """Make HTTP request to API with retry logic.

    Args:
        url: API endpoint URL.
        params: Query parameters.
        trace_id: Request trace ID for logging.

    Returns:
        JSON response data, or None if all retries failed.
    """
    for attempt in range(MAX_RETRIES):
        try:
            response = requests.get(url, params=params, timeout=RM_API_TIMEOUT)

            # Handle 404 (no results) - return empty response
            if response.status_code == 404:
                logger.info(f"[{trace_id}] No results found (404)")
                return {"results": [], "info": {"count": 0}}

            # Handle retryable errors
            if response.status_code in RETRYABLE_STATUS_CODES:
                delay = RETRY_BASE_DELAY * (2 ** attempt)
                logger.warning(
                    f"[{trace_id}] Retryable error {response.status_code}, "
                    f"attempt {attempt + 1}/{MAX_RETRIES}, waiting {delay}s"
                )
                time.sleep(delay)
                continue

            # Handle other errors
            response.raise_for_status()
            return response.json()

        except requests.Timeout as e:
            delay = RETRY_BASE_DELAY * (2 ** attempt)
            logger.warning(
                f"[{trace_id}] Timeout, attempt {attempt + 1}/{MAX_RETRIES}, waiting {delay}s"
            )
            if attempt < MAX_RETRIES - 1:
                time.sleep(delay)

        except requests.RequestException as e:
            delay = RETRY_BASE_DELAY * (2 ** attempt)
            logger.warning(
                f"[{trace_id}] Request error: {e}, attempt {attempt + 1}/{MAX_RETRIES}"
            )
            if attempt < MAX_RETRIES - 1:
                time.sleep(delay)

    return None


def _build_query_params(state: CharacterFinderState) -> Dict[str, str]:
    """Build query parameters from parsed state.

    Args:
        state: Current workflow state with parsed filters.

    Returns:
        Dictionary of query parameters.
    """
    params: Dict[str, str] = {}

    parsed_name = state.get("parsed_name")
    if parsed_name:
        params["name"] = parsed_name

    parsed_status = state.get("parsed_status")
    if parsed_status:
        params["status"] = parsed_status

    parsed_gender = state.get("parsed_gender")
    if parsed_gender:
        params["gender"] = parsed_gender

    parsed_species = state.get("parsed_species")
    if parsed_species:
        params["species"] = parsed_species

    return params


def _process_page_response(
    response_data: Dict[str, Any],
    page: int,
    trace_id: str
) -> tuple[List[Dict[str, Any]], int, Optional[str]]:
    """Process a single page response from the API.

    Args:
        response_data: JSON response from API.
        page: Current page number.
        trace_id: Request trace ID for logging.

    Returns:
        Tuple of (page_results, total_count, next_url).
    """
    # Handle empty results on first page
    if page == 1 and not response_data.get("results"):
        return [], 0, None

    # Extract results
    page_results = response_data.get("results", [])

    # Get total count and next URL from info
    total_count = 0
    next_url = None
    if "info" in response_data:
        info = response_data["info"]
        total_count = info.get("count", 0)
        next_url = info.get("next")
        if page == 1:
            logger.info(f"[{trace_id}] Total available characters: {total_count}")

    return page_results, total_count, next_url


def _fetch_all_pages(
    params: Dict[str, str],
    trace_id: str
) -> tuple[List[Dict[str, Any]], int, Optional[str]]:
    """Fetch all pages of results from the API.

    Args:
        params: Query parameters for first request.
        trace_id: Request trace ID for logging.

    Returns:
        Tuple of (all_results, total_count, error_message).
    """
    all_results: List[Dict[str, Any]] = []
    total_count = 0
    url: Optional[str] = f"{RM_API_BASE_URL}{RM_API_CHARACTER_ENDPOINT}"
    page = 1
    max_pages = 50

    while url and page <= max_pages:
        logger.debug(f"[{trace_id}] Fetching page {page}: {url}")

        # Use params only for first page
        request_params = params.copy() if page == 1 else None

        # Make API request
        response_data = _make_api_request_with_retry(url, request_params, trace_id)
        if response_data is None:
            return [], 0, f"API call failed after {MAX_RETRIES} retries"

        # Process page response
        page_results, page_count, next_url = _process_page_response(response_data, page, trace_id)

        # Update totals
        all_results.extend(page_results)
        if page == 1:
            total_count = page_count

        # Move to next page
        url = next_url
        page += 1

    if page > max_pages:
        logger.warning(f"[{trace_id}] Reached page limit ({max_pages}), stopping pagination")

    return all_results, total_count, None


def call_rm_api(state: CharacterFinderState) -> CharacterFinderState:
    """Call Rick & Morty API with retry logic.

    Constructs API query from parsed filters and fetches all matching results
    with pagination support. Implements exponential backoff for retryable errors
    (429, 5xx status codes).

    Args:
        state: Current workflow state with parsed filters.

    Returns:
        Updated state with api_response or api_error.
    """
    trace_id = state.get("trace_id", "unknown")
    logger.info(f"[{trace_id}] Calling Rick & Morty API")

    # Build query parameters
    params = _build_query_params(state)
    logger.info(f"[{trace_id}] API query parameters: {params}")

    # If no filters, use original query as name search
    if not params:
        query = state.get("query", "").strip()
        if query:
            params["name"] = query
            logger.info(f"[{trace_id}] No parsed filters, using query as name: {query}")
        else:
            state["api_error"] = "No search parameters could be extracted from query"
            warnings = state.get("warnings", [])
            warnings.append("Could not extract search parameters from query")
            state["warnings"] = warnings
            logger.warning(f"[{trace_id}] No search parameters available")
            return state

    # Fetch all pages of results
    all_results, total_count, error_msg = _fetch_all_pages(params, trace_id)

    # Handle errors
    if error_msg:
        logger.error(f"[{trace_id}] {error_msg}")
        state["api_error"] = error_msg
        return state

    # Store results
    state["api_response"] = {
        "results": all_results,
        "info": {"count": total_count}
    }
    state["total_available"] = total_count

    # Add warning if pagination was truncated
    if len(all_results) > 0 and total_count > len(all_results):
        warnings = state.get("warnings", [])
        warnings.append("Results truncated due to pagination limit")
        state["warnings"] = warnings

    logger.info(f"[{trace_id}] API call successful, fetched {len(all_results)} characters")
    logger.debug(f"[{trace_id}] {LOG_UPDATED_STATE}: {state}")

    return state


def normalize_results(state: CharacterFinderState) -> CharacterFinderState:
    """Transform API response to normalized format.

    Converts raw API response into a consistent format matching the
    CharacterResult model structure.

    Args:
        state: Current workflow state with api_response.

    Returns:
        Updated state with normalized_results list.
    """
    trace_id = state.get("trace_id", "unknown")
    logger.info(f"[{trace_id}] Normalizing results")

    # Check for API error
    if state.get("api_error"):
        logger.warning(f"[{trace_id}] Skipping normalization due to API error")
        state["normalized_results"] = []
        return state

    # Get raw results
    api_response = state.get("api_response")
    if api_response is None:
        logger.info(f"[{trace_id}] No API response available")
        state["normalized_results"] = []
        return state

    raw_results = api_response.get("results", [])

    if not raw_results:
        logger.info(f"[{trace_id}] No results to normalize")
        state["normalized_results"] = []
        return state

    # Normalize each result
    normalized: List[Dict[str, Any]] = []
    include_episodes = state.get("include_episodes", False)

    for char in raw_results:
        try:
            normalized_char: Dict[str, Any] = {
                "id": char.get("id", 0),
                "name": char.get("name", "Unknown"),
                "status": char.get("status", "unknown"),
                "species": char.get("species", "Unknown"),
                "type": char.get("type", ""),
                "gender": char.get("gender", "unknown"),
                "origin": char.get("origin", {}).get("name", "Unknown"),
                "location": char.get("location", {}).get("name", "Unknown"),
                "image": char.get("image", ""),
                "episode_count": len(char.get("episode", [])),
            }

            # Include episode URLs if requested
            if include_episodes:
                normalized_char["episodes"] = char.get("episode", [])
            else:
                normalized_char["episodes"] = None

            normalized.append(normalized_char)

        except Exception as e:
            logger.warning(f"[{trace_id}] Error normalizing character: {e}")
            continue

    state["normalized_results"] = normalized
    logger.info(f"[{trace_id}] Normalized {len(normalized)} results")
    logger.debug(f"[{trace_id}] {LOG_UPDATED_STATE}: {state}")

    return state


def finalize(state: CharacterFinderState) -> CharacterFinderState:
    """Apply limit, add warnings, and prepare final results.

    Applies the result limit, adds any final warnings, and prepares
    the final_results list for the response.

    Args:
        state: Current workflow state with normalized_results.

    Returns:
        Updated state with final_results and warnings.
    """
    trace_id = state.get("trace_id", "unknown")
    logger.info(f"[{trace_id}] Finalizing results")

    normalized = state.get("normalized_results", [])
    limit = state.get("limit", DEFAULT_LIMIT)
    total_available = state.get("total_available", 0)

    # Apply limit
    final_results = normalized[:limit]
    state["final_results"] = final_results

    # Get warnings list safely
    warnings = state.get("warnings", [])

    # Add warnings
    if not final_results and not state.get("api_error"):
        warnings.append("No characters found matching your query")

    if len(normalized) > limit:
        warnings.append(
            f"Results limited to {limit}. {total_available} total characters available."
        )

    state["warnings"] = warnings

    logger.info(
        f"[{trace_id}] Finalized {len(final_results)} results "
        f"(limit: {limit}, total available: {total_available})"
    )
    logger.debug(f"[{trace_id}] {LOG_UPDATED_STATE}: {state}")

    return state


# ============================================================================
# Workflow Construction
# ============================================================================


def build_workflow() -> CompiledStateGraph:
    """Construct the character finder workflow graph.

    Creates a linear workflow with the following nodes:
    1. init_state - Initialize trace ID and defaults
    2. parse_query - Extract search filters from natural language
    3. call_rm_api - Fetch data from Rick & Morty API
    4. normalize_results - Transform to consistent format
    5. finalize - Apply limits and prepare response

    Returns:
        Compiled LangGraph application ready for execution.
    """
    logger.info("Building character finder workflow")

    # Initialize workflow
    workflow = StateGraph(CharacterFinderState)

    # Add nodes
    workflow.add_node("init_state", init_state)
    workflow.add_node("parse_query", parse_query)
    workflow.add_node("call_rm_api", call_rm_api)
    workflow.add_node("normalize_results", normalize_results)
    workflow.add_node("finalize", finalize)

    # Define edges (linear workflow)
    workflow.add_edge("init_state", "parse_query")
    workflow.add_edge("parse_query", "call_rm_api")
    workflow.add_edge("call_rm_api", "normalize_results")
    workflow.add_edge("normalize_results", "finalize")
    workflow.add_edge("finalize", END)

    # Set entry point
    workflow.set_entry_point("init_state")

    compiled = workflow.compile()
    logger.info("Workflow compiled successfully")

    return compiled


# ============================================================================
# Application Lifecycle
# ============================================================================

# Global workflow instance
character_finder_workflow: Optional[CompiledStateGraph] = None


@asynccontextmanager
async def lifespan(_app: FastAPI):
    """Manage application lifecycle (startup/shutdown).

    On startup:
    - Logs server startup information
    - Compiles the LangGraph workflow

    On shutdown:
    - Logs shutdown message

    Args:
        _app: FastAPI application instance (unused).

    Yields:
        Control to the application.
    """
    # Startup
    global character_finder_workflow

    logger.info("=" * 60)
    logger.info("Starting Rick & Morty Character Finder API Server...")
    logger.info("=" * 60)

    # Build workflow
    logger.info("Building LangGraph workflow...")
    character_finder_workflow = build_workflow()
    assert character_finder_workflow is not None, "Failed to build workflow"
    logger.info("Workflow ready!")

    yield

    # Shutdown
    logger.info("")
    logger.info("=" * 60)
    logger.info("Shutting down Character Finder API Server...")
    logger.info("=" * 60)


# ============================================================================
# FastAPI Application
# ============================================================================

app = FastAPI(
    title="Rick & Morty Character Finder API",
    description="""
A production-ready API for searching Rick and Morty characters using natural language queries.

## Features
- Natural language query parsing
- Comprehensive character search
- Retry logic with exponential backoff
- Request tracing with unique IDs

## Example Queries
- "Who is Birdperson?"
- "Find all alive human characters"
- "Show me dead aliens"
- "Rick"
    """,
    version="1.0.0",
    lifespan=lifespan,
    docs_url="/docs",
    redoc_url="/redoc"
)


# ============================================================================
# API Endpoints
# ============================================================================


@app.get("/", include_in_schema=False)
async def root():
    """Redirect root to API documentation.

    Returns:
        Redirect response to /docs.
    """
    return RedirectResponse(url="/docs")


@app.get("/health", response_model=HealthResponse, tags=["Health"])
async def health_check():
    """Health check endpoint for load balancers and monitoring.

    Returns:
        Health status, service name, and version.
    """
    return HealthResponse(
        status="healthy",
        service="character-finder",
        version="1.0.0"
    )


@app.post(
    "/agent/character-finder",
    response_model=CharacterFinderResponse,
    tags=["Character Finder"],
    responses={
        200: {
            "description": "Successful response with character results",
            "model": CharacterFinderResponse
        },
        400: {
            "description": "Invalid request (empty query)",
            "content": {
                "application/json": {
                    "example": {"detail": "Query cannot be empty"}
                }
            }
        },
        502: {
            "description": "Rick & Morty API unavailable",
            "content": {
                "application/json": {
                    "example": {"detail": "Rick & Morty API is unavailable"}
                }
            }
        }
    }
)
async def find_characters(request: CharacterFinderRequest):
    """Search for Rick & Morty characters using natural language queries.

    This endpoint accepts natural language queries and returns matching characters
    from the Rick and Morty API. The query is parsed using heuristic rules to
    extract character attributes like name, status, gender, and species.

    Args:
        request: Character finder request containing query, limit, and options.

    Returns:
        Character finder response with results, trace ID, and parsed filters.

    Raises:
        HTTPException: 400 if query is empty, 502 if API is unavailable.

    Examples:
        - Query: "Who is Birdperson?" -> Returns Birdperson character
        - Query: "alive human" -> Returns all alive human characters
        - Query: "Rick" -> Returns all characters named Rick
    """
    # Validate query
    query = request.query.strip()
    if not query:
        logger.warning("Received empty query")
        raise HTTPException(
            status_code=400,
            detail="Query cannot be empty"
        )

    logger.info(f"Received character search request: '{query}'")

    # Ensure workflow is initialized
    if character_finder_workflow is None:
        logger.error("Workflow not initialized")
        raise HTTPException(
            status_code=503,
            detail="Service not ready - workflow not initialized"
        )

    try:
        # Prepare initial state
        initial_state: CharacterFinderState = {
            "query": query,
            "limit": request.limit,
            "include_episodes": request.include_episodes,
        }

        # Execute workflow
        result = character_finder_workflow.invoke(initial_state)

        # Check for API errors
        if result.get("api_error"):
            logger.error(f"API error: {result['api_error']}")
            raise HTTPException(
                status_code=502,
                detail=f"Rick & Morty API error: {result['api_error']}"
            )

        # Build response
        final_results = result.get("final_results", [])
        character_results = [
            CharacterResult(**char) for char in final_results
        ]

        response = CharacterFinderResponse(
            trace_id=result.get("trace_id", "unknown"),
            query=query,
            parsed_filters={
                "name": result.get("parsed_name"),
                "status": result.get("parsed_status"),
                "gender": result.get("parsed_gender"),
                "species": result.get("parsed_species"),
            },
            count=len(character_results),
            total_available=result.get("total_available", 0),
            results=character_results,
            warnings=result.get("warnings", [])
        )

        logger.info(
            f"[{response.trace_id}] Request completed: {response.count} results returned"
        )

        return response

    except HTTPException:
        # Re-raise HTTP exceptions
        raise

    except Exception as e:
        logger.exception(f"Unexpected error processing request: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Internal server error: {str(e)}"
        )


# ============================================================================
# Main Execution
# ============================================================================


def main():
    """Launch the FastAPI server with configurable options.

    Parses command-line arguments for host, port, and reload mode,
    then starts the uvicorn server.

    Command-line Arguments:
        --host: Host to bind to (default: 0.0.0.0)
        --port: Port to bind to (default: 8000)
        --reload: Enable auto-reload for development
    """
    parser = argparse.ArgumentParser(
        description="Rick & Morty Character Finder API Server",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
    uv run python 03/characterfinder.py
    uv run python 03/characterfinder.py --port 3000
    uv run python 03/characterfinder.py --host 127.0.0.1 --port 8080
    uv run python 03/characterfinder.py --reload
        """
    )
    parser.add_argument(
        "--host",
        default=DEFAULT_HOST,
        help=f"Host to bind to (default: {DEFAULT_HOST})"
    )
    parser.add_argument(
        "--port",
        type=int,
        default=DEFAULT_PORT,
        help=f"Port to bind to (default: {DEFAULT_PORT})"
    )
    parser.add_argument(
        "--reload",
        action="store_true",
        help="Enable auto-reload for development"
    )

    args = parser.parse_args()

    print(f"\nStarting Character Finder API Server on {args.host}:{args.port}")
    if args.reload:
        print("Development mode: auto-reload enabled")
    print(f"API Documentation: http://{args.host}:{args.port}/docs\n")

    uvicorn.run(
        "characterfinder:app",
        host=args.host,
        port=args.port,
        reload=args.reload
    )


if __name__ == "__main__":
    main()
