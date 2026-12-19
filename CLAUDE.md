# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## urmom-bot Project Information

urmom-bot is a Discord bot that generates AI-powered "ur mom" jokes, country-specific humor, impersonates famous people, and maintains conversational memory about users. The bot uses multiple AI providers (Gemini Flash, Gemma, Grok, Claude) with automatic retry and fallback logic.

## Development Setup

### Environment Setup
1. Activate virtual environment: `source .venv/bin/activate`
2. Install dependencies: `pip install -r bot/requirements-dev.txt` (runtime deps plus pytest)

## Testing

pytest, configured in `pyproject.toml`; run from the repo root.

```bash
source .venv/bin/activate && python -m pytest bot/tests/unit            # unit tests only, offline, fast
source .venv/bin/activate && python -m pytest                           # unit + integration tests without an AI client
source .venv/bin/activate && python -m pytest -m jev                    # only Jev tests
source .venv/bin/activate && python -m pytest -m "jev or claude_haiku"  # only Jev and Haiku tests
```

### Test Structure
- Unit tests: `bot/tests/unit/`; integration tests: `bot/tests/integration/`
- Native pytest functions and fixtures; async tests need no decorator (`asyncio_mode = "auto"`)
- **AI providers in integration tests** (`bot/tests/conftest.py`):
  - The client profile registry (`PROFILES`) is the single source of truth: client mark,
    how to check availability (env key or CLI on PATH), and how to build the client (mirrors `container.py`)
  - Client-specific tests request a per-profile fixture (`claude_client`, `codex_luna_client`, ...)
  - Capability tests declare their clients: `@pytest.mark.parametrize("ai_client", client_params("gemma", "claude"), indirect=True)`
  - Every client has its own mark: `claude` is Opus, `claude_haiku` is Haiku, `codex` is gpt-6-astra, `codex_luna` is
    gpt-6-luna. The same name is used for the mark, profile id, test id and `<name>_client` fixture
  - AI clients are all off by default, with no groups or enabling flags: `-m` must name each client under test, otherwise
    its tests skip. This makes real calls: gemini, grok, deepseek and jev are paid; claude and codex are heavy on the
    5h CLI quota
  - Client marks are applied automatically and name only the client under test. Helper clients (e.g. Haiku summarizing
    in a grok test) are unmarked and don't need to be named; use `claude_haiku` for them
  - Tests whose client is named but unavailable (missing key or CLI) skip
  - Never read provider credentials with `os.getenv` in test files
- `@pytest.mark.unreliable(reason=...)` marks judgment calls models legitimately disagree on (borderline humor,
  mixed-language detection, which details a summary keeps): they still run, but a failure shows as XFAIL, not FAILED
- Router integration tests accept `NOTSURE` where the message is genuinely ambiguous; production falls through to the next client
- Shared test doubles: `NullTelemetry`, `NullRedisCache`, `FakeStore` / `FakeUserResolver` (physics chat corpus), `request_helpers`
- **Telemetry Guidelines**:
  - Use `NullTelemetry()` from `null_telemetry` (or the `telemetry` fixture) in tests for classes requiring telemetry
  - Telemetry is a required dependency - never None or optional
  - Don't add defensive checks like `if self.telemetry:` - assume it's always present
  - Classes can safely call telemetry methods without null checks

## Architecture Overview

### Core Components
- **app.py**: Main Discord bot entry point with event handlers
- **container.py**: Dependency injection container for all services (see `bot/documents/di_refactor.md`)
- **ai_router.py**: Routes user messages to appropriate AI handlers (FAMOUS, GENERAL, FACT, SCHEDULE, NONE); tier-1 route selection is delegated to a `RouteSelector`
- **route_selector.py**: `LlmRouteSelector` (prompted LLM, may answer NOTSURE), `JevRouteSelector` (one Jev choice question over the definite routes; highest probability wins, NOTSURE when it is below `min_probability`), `CompositeRouteSelector` (falls through on NOTSURE or error)
- **store.py**: PostgreSQL database interactions and guild configuration with LRU caching
- **schemas.py**: Pydantic schemas for structured AI responses (see `bot/documents/structured_output.md`)

### AI Clients
- **ai_client.py**: Abstract base class for AI providers
- **gemini_client.py**: Google Gemini Flash (fast, general-purpose, grounding)
- **gemma_client.py**: Google Gemma (structured output, language tasks)
- **grok_client.py**: xAI Grok (creative tasks, jokes, celebrity impersonation)
- **claude_client.py**: Anthropic Claude via the Claude Code CLI
- **jev_client.py**: TypeSafe AI Jev "System One" decision model (not an `AIClient`). Questions are pydantic models with `Choice[...]`/`Noul`/`Score` fields declared via `choice()`/`noul()`/`score()`; `JevClient.ask(state, Model)` returns the model populated with probability-bearing answers. Only created when `JEV_API_KEY` is set
- **ai_client_wrappers.py**: `RetryAIClient` and `CompositeAIClient` for reliability
  - `CompositeAIClient` supports `shuffle=True` for randomized client order
  - **See `bot/documents/llm_fallback.md` for complete fallback strategy**

### Generators & Handlers
- **joke_generator.py**: Joke generation with adaptive learning
- **famous_person_generator.py**: Celebrity impersonation
- **general_query_generator.py**: General queries with memory context
- **fact_handler.py**: "remember" and "forget" commands
- **country_resolver.py**: Flag emoji to country mapping
- **wisdom_generator.py**: Philosophical wisdom generation from conversation context with creative freedom
- **schedule_handler.py** / **schedule_engine.py**: Scheduled task management and the per-minute firing loop
  - **See `bot/documents/scheduled_tasks.md` for the design, including run-to-run continuation**
- **task_history_summarizer.py**: Summary of a scheduled task's previous runs, shaped by the task prompt

### Memory & Conversation
- **memory_manager.py**: User memory system (facts + daily summaries)
  - **See `bot/documents/memory.md` for complete memory architecture**
- **conversation_graph.py**: Graph-based message threading and reply chain tracking
  - **See `bot/documents/conversation_history.md` for algorithm details**
- **message_node.py**: Message data structure with reply metadata

### Supporting Services
- **open_telemetry.py**: Observability and metrics collection
- **config.py**: Centralized configuration from environment variables
- **language_detector.py**: AI-powered language detection
  - **See `bot/documents/language_detection.md` for language handling architecture**
- **user_resolver.py**: Resolves user IDs to display names, handles mentions
- **attachment_processor.py**: Processes images and attachments for AI analysis
- **response_summarizer.py**: Condenses long AI responses to fit Discord limits
- **research_handoff.py**: Message-attached research notes passed between bot responses via Redis
- **request_context.py**: `RequestContextBuilder` builds the shared `<memories>` and `<conversation_history>` blocks for general, famous person, wisdom, and devil's advocate generators; research handoffs are embedded only with `include_handoffs=True` (general only)

## Project Structure
- Main code: `bot/src/`
- Tests: `bot/tests/`
- Documentation: `bot/documents/` (detailed design docs)
- Virtual environment: `.venv/`
- Database: PostgreSQL with Docker setup
- Use `PYTHONPATH=bot/src:bot/tests` to set Python path

## Code Style Guidelines

### Type Hints
- **Required**: All functions and methods must have complete type hints
- **Modern syntax**: Use modern union syntax (`int | None` instead of `Optional[int]`)
- **Return types**: Always specify return types, including `None` when applicable
- **Parameters**: Type hint all parameters including `self` context when needed
- **Collections**: Use specific collection types (`list[str]` instead of `List[str]` when possible)

### Examples
```python
# Good - Complete type hints with modern syntax
async def fetch_message(message_id: int) -> MessageNode | None:
    pass

def process_data(items: list[str], count: int = 10) -> dict[str, Any]:
    pass

def create_handler() -> Callable[[str], Awaitable[None]]:
    pass

# Avoid - Missing or old-style type hints
def fetch_message(message_id):  # Missing types
    pass

def process_data(items: Optional[List[str]]) -> Dict[str, Any]:  # Old syntax
    pass
```

### Import Guidelines
- Use `from typing import Callable, Awaitable` for function type hints
- Import specific types needed rather than importing everything from typing

### Exception Logging
- **All exceptions must be logged at ERROR level** with full stack trace
- **Format**: `logger.error(f"descriptive error based on operation: {e}", exc_info=True)`
- **Description**: Include what operation was being attempted when the error occurred
- **Examples**:
  ```python
  # Good - Descriptive error with operation context
  except ValueError as e:
      logger.error(f"Failed to parse user configuration: {e}", exc_info=True)

  except APIException as e:
      logger.error(f"OpenAI API call failed during joke generation: {e}", exc_info=True)

  # Avoid - Generic or missing error logging
  except Exception as e:
      logger.warning(f"Error: {e}")  # Wrong level, no context, no stack trace
  ```

### Telemetry Span Attributes
- **Reuse attribute names consistently** across different components when they represent the same concept
- **Common attribute names** should be standardized for easier aggregation and analysis in observability tools
- **Cache hit tracking**: Whenever there's caching involved, surrounding open telemetry span should have `cache_hit` attribute
- **Avoid inconsistent naming**:
  ```python
  # Avoid - Different names for same concept across components
  span.set_attribute("confidence", score)           # In one component
  span.set_attribute("detection_confidence", score) # In another component
  span.set_attribute("lang_confidence", score)      # In third component
  ```
- **When creating new attributes**, check existing codebase for similar concepts and reuse existing names

## Development Workflow

### When to Read Detailed Documentation

Refer to `bot/documents/` for detailed design documentation:

- **Memory System** (`memory.md`):
  - When working on user memory, daily summaries, or context merging
  - Understanding caching strategy (TTL vs LRU vs database)
  - Memory operations (remember/forget)
  - Batch processing and concurrent operations

- **LLM Fallback Strategy** (`llm_fallback.md`):
  - When adding new AI-powered features
  - Choosing which AI client to use for a specific task
  - Understanding retry policies (max_time vs max_tries)
  - Setting up CompositeAIClient with proper fallback chains

- **Conversation History** (`conversation_history.md`):
  - When working on message threading or reply chains
  - Understanding the tik/tok graph exploration algorithm
  - Lazy processing and message materialization
  - Article extraction from embeds

- **Language Detection** (`language_detection.md`):
  - When adding multilingual support to new features
  - Understanding language propagation through the request chain
  - Handling translation requests and mixed-language scenarios

- **Structured Output** (`structured_output.md`):
  - When creating new Pydantic schemas for AI responses
  - Understanding how structured output works across different AI providers

- **Dependency Injection** (`di_refactor.md`):
  - When adding new services to the container
  - Understanding how components are wired together

### Code Quality Checks
- **After making file changes**: Always run `ruff` to check files for linting issues and formatting
- Use `ruff check` for linting and `ruff format` for code formatting
