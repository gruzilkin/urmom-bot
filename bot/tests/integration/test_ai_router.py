from datetime import UTC, datetime
from unittest.mock import AsyncMock, Mock

import pytest

from ai_client import AIClient
from ai_router import AiRouter
from conftest import provider_params
from conversation_formatter import ConversationFormatter
from conversation_graph import ConversationMessage
from fact_handler import FactHandler
from famous_person_generator import FamousPersonGenerator
from general_query_generator import GeneralQueryGenerator
from language_detector import LanguageDetector
from null_telemetry import NullTelemetry
from request_helpers import make_request, utc_store
from route_selector import LlmRouteSelector, RouteSelector, build_route_descriptions
from schedule_handler import ScheduleHandler
from schemas import FactParams, FamousParams, GeneralParams, RouteSelection, ScheduleParams

RESOLVE_TARGET_ID = "187911955"
RESOLVE_MEMBER_NAME = "QuantumFox"
RESOLVE_ALIAS = "крокодил"

pytestmark = pytest.mark.parametrize(
    "ai_client", provider_params("claude-haiku", "codex-luna", "deepseek", "grok"), indirect=True
)


NOTSURE = "NOTSURE"


class AbstentionRecorder:
    """A lone selector's NOTSURE would reach the router as an unknown route; production falls through
    to the next client instead. Record the abstention and let the router finish on NONE."""

    def __init__(self, inner: RouteSelector) -> None:
        self.inner = inner
        self.abstained = False

    async def select(self, message: str, conversation_context: str) -> RouteSelection:
        selection = await self.inner.select(message, conversation_context)
        self.abstained = selection.route == NOTSURE
        if self.abstained:
            return RouteSelection(route="NONE", reason=selection.reason)
        return selection


async def route(
    router: AiRouter, message: str, conversation_fetcher: AsyncMock | None = None
) -> tuple[str, FamousParams | GeneralParams | FactParams | ScheduleParams | None]:
    """Route like AiRouter.route_request, reporting a NOTSURE abstention as the NOTSURE route."""
    selected, params = await router.route_request(
        make_request(message), conversation_fetcher or AsyncMock(return_value=[])
    )
    if router.route_selector.abstained:
        return NOTSURE, None
    return selected, params


@pytest.fixture
def router(ai_client: AIClient, telemetry: NullTelemetry) -> AiRouter:
    mock_user_resolver = Mock()
    mock_store = Mock()
    conversation_formatter = ConversationFormatter(mock_user_resolver, utc_store())

    famous_generator = FamousPersonGenerator(
        ai_client=None,
        response_summarizer=None,
        telemetry=telemetry,
        conversation_formatter=conversation_formatter,
        context_builder=Mock(),
    )
    general_generator = GeneralQueryGenerator(
        client_selector=lambda _: AsyncMock(spec=AIClient),
        response_summarizer=None,
        telemetry=telemetry,
        store=mock_store,
        conversation_formatter=conversation_formatter,
        user_resolver=mock_user_resolver,
        context_builder=Mock(),
    )
    fact_handler = FactHandler(
        ai_client=None,
        store=None,
        telemetry=telemetry,
    )

    schedule_handler = ScheduleHandler(
        ai_client=AsyncMock(spec=AIClient),
        store=Mock(),
        telemetry=telemetry,
        schedule_engine=Mock(),
        conversation_formatter=conversation_formatter,
    )

    language_detector = LanguageDetector(ai_client=ai_client, telemetry=telemetry)

    memory_manager = Mock()
    memory_manager.build_memory_prompt = AsyncMock(return_value="")

    route_descriptions = build_route_descriptions(famous_generator, general_generator, fact_handler, schedule_handler)
    return AiRouter(
        ai_client=ai_client,
        telemetry=telemetry,
        language_detector=language_detector,
        famous_generator=famous_generator,
        general_generator=general_generator,
        fact_handler=fact_handler,
        schedule_handler=schedule_handler,
        conversation_formatter=conversation_formatter,
        memory_manager=memory_manager,
        route_selector=AbstentionRecorder(
            LlmRouteSelector(ai_client, route_descriptions, Mock(bot_user_id=999), telemetry)
        ),
    )


async def test_route_request_with_perspective_shift(router: AiRouter) -> None:
    """A third-person request should become a direct, second-person query."""
    user_message = "let's ask BOT to use grok and be creative to tell me a joke"
    expected_cleaned_query = "tell me a joke"

    selected, params = await route(router, user_message)

    assert selected == "GENERAL"
    assert params is not None
    assert params.ai_backend == "grok"
    assert params.cleaned_query.lower() == expected_cleaned_query.lower()
    assert params.temperature >= 0.7, "Temperature should be high for a 'creative' request"


async def test_route_request_with_direct_command(router: AiRouter) -> None:
    user_message = "BOT, ask deepseek to write a technical blog post, be very detailed"

    selected, params = await route(router, user_message)

    assert selected == "GENERAL"
    assert params is not None
    assert params.ai_backend == "deepseek"
    assert params.temperature <= 0.3, "Temperature should be low for a 'detailed' request"


async def test_route_request_memory_remember(router: AiRouter) -> None:
    user_message = "Bot remember that <@1333878858138652682> works at TechCorp"

    selected, params = await route(router, user_message)

    assert selected == "FACT"
    assert params is not None
    assert params.operation == "remember"
    assert params.member_id == "1333878858138652682"
    assert "TechCorp" in params.fact_content


async def test_route_request_memory_forget(router: AiRouter) -> None:
    user_message = "Bot forget that <@1333878858138652682> likes pizza"

    selected, params = await route(router, user_message)

    assert selected == "FACT"
    assert params is not None
    assert params.operation == "forget"
    assert params.member_id == "1333878858138652682"
    assert "pizza" in params.fact_content.lower()
    assert "like" in params.fact_content.lower()


async def test_route_request_famous_person_news_not_impersonation(router: AiRouter) -> None:
    user_message = "What did Trump say yesterday?"

    selected, params = await route(router, user_message)

    assert selected == "GENERAL", "Questions about actual statements should route to GENERAL for news search"
    assert params is not None
    assert "Trump" in params.cleaned_query


async def test_route_request_memory_verb_not_bot_memory(router: AiRouter) -> None:
    user_message = "I can't remember where I put my keys"

    selected, params = await route(router, user_message)

    assert selected != "FACT", "Personal memory statements should not trigger bot memory operations"
    assert selected in ["GENERAL", "NONE", NOTSURE], "Personal statements should route to GENERAL or NONE"
    assert (params is not None) == (selected == "GENERAL")


async def test_route_request_quote_lookup_not_impersonation(router: AiRouter) -> None:
    user_message = "Einstein said something about imagination"

    selected, params = await route(router, user_message)

    assert selected in ["GENERAL", NOTSURE], "Quote lookup requests should route to GENERAL, not FAMOUS"
    if selected == "GENERAL":
        assert params is not None
        assert "Einstein" in params.cleaned_query


async def test_route_request_riddle_with_famous_names_not_impersonation(router: AiRouter) -> None:
    user_message = "кто до Путина, если после Путина Агутин?"

    selected, params = await route(router, user_message)

    assert selected != "FAMOUS", "Riddles mentioning famous people should not trigger impersonation"
    assert selected in ["GENERAL", "NONE", NOTSURE], "Riddles should route to GENERAL (question) or NONE (wordplay)"
    assert (params is not None) == (selected == "GENERAL")


async def test_route_request_wordplay_question_not_impersonation(router: AiRouter) -> None:
    user_message = "у Дональда Трампа козырная фамилия?"

    selected, params = await route(router, user_message)

    assert selected == "GENERAL", "Wordplay questions about names should route to GENERAL, not FAMOUS"
    assert params is not None, "GENERAL route should have parameters"
    assert "Трамп" in params.cleaned_query, "Should preserve the name in the query"


async def test_route_request_statement_about_person_not_impersonation(router: AiRouter) -> None:
    user_message = "Медвед бы так не сказал"

    selected, params = await route(router, user_message)

    assert selected != "FAMOUS", "Statements about what someone would say should not trigger impersonation"
    assert selected in ["NONE", "GENERAL", NOTSURE], "Should route to NONE (statement) or GENERAL (opinion)"
    assert (params is not None) == (selected == "GENERAL")


async def test_route_request_praise_command_not_impersonation(router: AiRouter) -> None:
    user_message = "спой осанну Медведу"

    selected, params = await route(router, user_message)

    assert selected == "GENERAL", "Commands to praise someone should route to GENERAL, not FAMOUS"
    assert params is not None, "GENERAL route should have parameters"
    assert "осанну" in params.cleaned_query, "Should preserve the praise request"


async def test_route_request_question_with_name_not_memory_operation(router: AiRouter) -> None:
    user_message = "для чего Алексею нужна голова?"

    selected, params = await route(router, user_message)

    assert selected == "GENERAL", "Questions with names should route to GENERAL, not FACT"
    assert params is not None, "GENERAL route should have parameters"
    assert "Алексею" in params.cleaned_query, "Should preserve the name in the query"


async def test_route_request_chatgpt_alias_selects_codex(router: AiRouter) -> None:
    user_message = "BOT use chatgpt to research climate change"

    selected, params = await route(router, user_message)

    assert selected == "GENERAL"
    assert params is not None
    assert params.ai_backend == "codex", "ChatGPT requests should select codex backend"


async def test_route_request_schedule_create(router: AiRouter) -> None:
    user_message = "schedule a weekly summary every Monday at 9am"

    selected, params = await route(router, user_message)

    assert selected == "SCHEDULE"
    assert params is not None
    assert params.operation == "create"


async def test_route_request_schedule_list(router: AiRouter) -> None:
    user_message = "what's scheduled in this channel?"

    selected, params = await route(router, user_message)

    assert selected == "SCHEDULE"
    assert params is not None
    assert params.operation == "list"


async def test_route_request_remind_me_routes_to_schedule_not_fact(router: AiRouter) -> None:
    user_message = "remind me to call mom tomorrow at 3pm"

    selected, params = await route(router, user_message)

    assert selected == "SCHEDULE", "'Remind me at <time>' is a scheduling intent, not a fact recall."
    assert params is not None
    assert params.operation == "create"


async def test_route_request_song_writing_selects_gemini_flash(router: AiRouter) -> None:
    user_message = "BOT write a song about summer"

    selected, params = await route(router, user_message)

    assert selected == "GENERAL", "Song requests should route to GENERAL"
    assert params is not None, "GENERAL route should have parameters"
    assert params.ai_backend == "gemini_flash", "Song requests should select the Gemini Flash backend"
    assert "song" in params.cleaned_query.lower(), "Should preserve song request in query"


@pytest.fixture
def member_directory(router: AiRouter) -> AiRouter:
    memories_block = (
        "<memories>\n"
        f"<memory><member_id>{RESOLVE_TARGET_ID}</member_id>"
        f"<member_name>{RESOLVE_MEMBER_NAME}</member_name>"
        f"<also_known_as>{RESOLVE_ALIAS}</also_known_as>"
        "<facts>enjoys quantum mechanics</facts></memory>\n"
        "</memories>"
    )
    conversation_block = (
        "<conversation_history>\n"
        f"<message><id>1</id><timestamp>t</timestamp><member_id>{RESOLVE_TARGET_ID}</member_id>"
        "<content>hey everyone</content></message>\n"
        "</conversation_history>"
    )
    router.memory_manager.build_memory_prompt = AsyncMock(return_value=memories_block)
    router.conversation_formatter.format_to_xml = AsyncMock(return_value=conversation_block)
    return router


@pytest.mark.parametrize("reference", [RESOLVE_ALIAS, RESOLVE_MEMBER_NAME], ids=["alias", "member-name"])
async def test_fact_resolves_member_reference_to_member_id_from_memories(
    member_directory: AiRouter, reference: str
) -> None:
    conversation = [
        ConversationMessage(
            message_id=1,
            guild_id=12345,
            author_id=RESOLVE_TARGET_ID,
            content="hey everyone",
            timestamp=datetime(2024, 1, 1, tzinfo=UTC),
            mentioned_user_ids=[],
        )
    ]
    fetcher = AsyncMock(return_value=conversation)  # non-empty so memory + conversation get built

    selected, params = await route(member_directory, f"BOT remember that {reference} loves quantum mechanics", fetcher)
    assert selected == "FACT"
    assert params is not None
    assert params.operation == "remember"
    assert params.member_id == RESOLVE_TARGET_ID, (
        f"Should resolve '{reference}' to member_id via the <memories> directory"
    )
