from dataclasses import dataclass
from unittest.mock import AsyncMock, Mock

import pytest

from ai_client import AIClient
from ai_router import AiRouter
from conftest import provider_params
from conversation_formatter import ConversationFormatter
from fact_handler import FactHandler
from fake_store import FakeStore
from famous_person_generator import FamousPersonGenerator
from general_query_generator import GeneralQueryGenerator
from language_detector import LanguageDetector
from null_telemetry import NullTelemetry
from request_helpers import make_request, utc_store
from route_selector import LlmRouteSelector, build_route_descriptions

pytestmark = pytest.mark.parametrize("ai_client", provider_params("codex", "gemma", "deepseek", "grok"), indirect=True)


@dataclass
class FactTestContext:
    fact_handler: FactHandler
    ai_router: AiRouter
    store: FakeStore
    guild_id: int
    target_user_id: int


@pytest.fixture
def ctx(ai_client: AIClient, telemetry: NullTelemetry) -> FactTestContext:
    store = FakeStore()
    user_resolver = store.user_resolver
    conversation_formatter = ConversationFormatter(user_resolver, utc_store())

    fact_handler = FactHandler(
        ai_client=ai_client,
        store=store,
        telemetry=telemetry,
    )

    famous_generator = FamousPersonGenerator(
        ai_client=Mock(),
        response_summarizer=Mock(),
        telemetry=telemetry,
        conversation_formatter=conversation_formatter,
        context_builder=Mock(),
    )
    famous_generator.get_parameter_schema = Mock(
        side_effect=Exception("Should not extract FAMOUS params in FACT tests")
    )
    famous_generator.get_parameter_extraction_prompt = Mock(
        side_effect=Exception("Should not extract FAMOUS params in FACT tests")
    )

    general_generator = GeneralQueryGenerator(
        client_selector=lambda _: AsyncMock(spec=AIClient),
        response_summarizer=Mock(),
        telemetry=telemetry,
        store=Mock(),
        conversation_formatter=conversation_formatter,
        user_resolver=user_resolver,
        context_builder=Mock(),
    )
    general_generator.get_parameter_schema = Mock(
        side_effect=Exception("Should not extract GENERAL params in FACT tests")
    )
    general_generator.get_parameter_extraction_prompt = Mock(
        side_effect=Exception("Should not extract GENERAL params in FACT tests")
    )

    schedule_handler = Mock()
    schedule_handler.get_route_description = Mock(return_value="SCHEDULE: scheduling")
    schedule_handler.get_parameter_schema = Mock(
        side_effect=Exception("Should not extract SCHEDULE params in FACT tests")
    )
    schedule_handler.get_parameter_extraction_prompt = Mock(
        side_effect=Exception("Should not extract SCHEDULE params in FACT tests")
    )

    language_detector = LanguageDetector(ai_client=ai_client, telemetry=telemetry)

    memory_manager = Mock()
    memory_manager.build_memory_prompt = AsyncMock(return_value="")

    route_descriptions = build_route_descriptions(famous_generator, general_generator, fact_handler, schedule_handler)
    ai_router = AiRouter(
        ai_client=ai_client,
        telemetry=telemetry,
        language_detector=language_detector,
        famous_generator=famous_generator,
        general_generator=general_generator,
        fact_handler=fact_handler,
        schedule_handler=schedule_handler,
        conversation_formatter=conversation_formatter,
        memory_manager=memory_manager,
        route_selector=LlmRouteSelector(ai_client, route_descriptions, Mock(bot_user_id=999), telemetry),
    )

    guild_id = store.physics_guild_id
    physicist_ids = store.physicist_ids

    return FactTestContext(
        fact_handler=fact_handler,
        ai_router=ai_router,
        store=store,
        guild_id=guild_id,
        target_user_id=physicist_ids["Einstein"],
    )


async def test_remember_fact_for_new_user(ctx: FactTestContext) -> None:
    fact_content = "they like chocolate cake"

    response = await ctx.fact_handler._remember_fact(ctx.guild_id, ctx.target_user_id, fact_content, "English")

    saved_memory = await ctx.store.get_user_facts(ctx.guild_id, ctx.target_user_id)
    assert saved_memory is not None, "Memory should be saved to store"

    saved_memory_lower = saved_memory.lower()
    assert "chocolate" in saved_memory_lower, "Memory should contain 'chocolate'"
    assert "cake" in saved_memory_lower, "Memory should contain 'cake'"

    assert response is not None, "Should return confirmation message"
    assert len(response) > 10, "Confirmation should be substantial"
    response_lower = response.lower()
    fact_terms = ["chocolate", "cake", "remember"]
    assert sum(1 for term in fact_terms if term in response_lower) >= 2, (
        f"Confirmation should mention specific fact content. Got: {response}"
    )


async def test_remember_additional_fact_merges_memory(ctx: FactTestContext) -> None:
    existing_memory = "they like chocolate cake"
    new_fact = "they work at Google"

    ctx.store.set_user_facts(ctx.guild_id, ctx.target_user_id, existing_memory)

    response = await ctx.fact_handler._remember_fact(ctx.guild_id, ctx.target_user_id, new_fact, "English")

    updated_memory = await ctx.store.get_user_facts(ctx.guild_id, ctx.target_user_id)
    updated_memory_lower = updated_memory.lower()

    assert "chocolate" in updated_memory_lower, "Should retain original chocolate fact"
    assert "cake" in updated_memory_lower, "Should retain original cake fact"
    assert "google" in updated_memory_lower, "Should contain new Google fact"
    assert "work" in updated_memory_lower, "Should contain work information"

    assert "google" in response.lower(), f"Confirmation should mention Google. Got: {response}"


async def test_forget_existing_fact(ctx: FactTestContext) -> None:
    existing_memory = "they like chocolate cake and they work at Google"
    fact_to_forget = "they work at Google"

    ctx.store.set_user_facts(ctx.guild_id, ctx.target_user_id, existing_memory)

    response = await ctx.fact_handler._forget_fact(ctx.guild_id, ctx.target_user_id, fact_to_forget, "English")

    updated_memory = await ctx.store.get_user_facts(ctx.guild_id, ctx.target_user_id)
    updated_memory_lower = updated_memory.lower()

    assert "google" not in updated_memory_lower, "Should have removed Google fact"
    assert "work" not in updated_memory_lower, "Should have removed work information"
    assert "chocolate" in updated_memory_lower, "Should retain chocolate fact"
    assert "cake" in updated_memory_lower, "Should retain cake fact"

    response_lower = response.lower()
    forgotten_terms = ["forgotten", "google", "work"]
    assert sum(1 for term in forgotten_terms if term in response_lower) >= 2, (
        f"Confirmation should mention what was forgotten. Got: {response}"
    )


async def test_forget_nonexistent_fact(ctx: FactTestContext) -> None:
    existing_memory = "they like chocolate cake"
    nonexistent_fact = "they dislike pizza"

    ctx.store.set_user_facts(ctx.guild_id, ctx.target_user_id, existing_memory)

    response = await ctx.fact_handler._forget_fact(ctx.guild_id, ctx.target_user_id, nonexistent_fact, "English")

    unchanged_memory = await ctx.store.get_user_facts(ctx.guild_id, ctx.target_user_id)
    assert unchanged_memory == existing_memory, "Memory should remain unchanged"

    response_lower = response.lower()
    not_found_terms = ["not found", "couldn't find", "don't have"]
    assert any(term in response_lower for term in not_found_terms), (
        f"Confirmation should indicate fact not found. Got: {response}"
    )


async def test_forget_fact_no_existing_memory(ctx: FactTestContext) -> None:
    fact_to_forget = "they like pizza"

    response = await ctx.fact_handler._forget_fact(ctx.guild_id, ctx.target_user_id, fact_to_forget, "English")

    memory = await ctx.store.get_user_facts(ctx.guild_id, ctx.target_user_id)
    assert memory is None, "No memory should exist for user"

    response_lower = response.lower()
    no_memory_terms = ["no memory", "don't have", "no information"]
    assert any(term in response_lower for term in no_memory_terms), (
        f"Confirmation should indicate no memory exists. Got: {response}"
    )


async def test_language_preservation_english_fact(ctx: FactTestContext) -> None:
    english_fact = "they are a software engineer"

    response = await ctx.fact_handler._remember_fact(ctx.guild_id, ctx.target_user_id, english_fact, "English")

    saved_memory = await ctx.store.get_user_facts(ctx.guild_id, ctx.target_user_id)
    assert "engineer" in saved_memory.lower(), "Memory should contain engineering fact"

    assert "engineer" in response.lower(), "Confirmation should mention engineer"
    non_english_patterns = ["я ", "что ", "они "]
    assert not any(pattern in response.lower() for pattern in non_english_patterns), (
        f"English fact should generate English confirmation. Got: {response}"
    )


async def test_confirmation_message_quality(ctx: FactTestContext) -> None:
    specific_fact = "they graduated from MIT in 2020"

    response = await ctx.fact_handler._remember_fact(ctx.guild_id, ctx.target_user_id, specific_fact, "English")

    response_lower = response.lower()
    specific_terms = ["mit", "graduated", "2020"]
    assert sum(1 for term in specific_terms if term in response_lower) >= 2, (
        f"Confirmation should mention specific details. Got: {response}"
    )

    generic_phrases = [
        "i'll remember that about",
        "information stored",
        "data saved",
    ]
    assert not any(phrase in response_lower for phrase in generic_phrases), (
        f"Confirmation should be specific, not generic. Got: {response}"
    )

    action_words = ["remember", "recall", "note"]
    assert any(word in response_lower for word in action_words), (
        f"Confirmation should indicate the action taken. Got: {response}"
    )


async def test_end_to_end_russian_language_preservation(ctx: FactTestContext) -> None:
    rutherford_id = ctx.store.physicist_ids["Rutherford"]
    russian_message = f"БОТ запомни что <@{rutherford_id}> так же известен как Крокодил"

    route, params = await ctx.ai_router.route_request(
        make_request(russian_message, guild_id=ctx.guild_id), AsyncMock(return_value=[])
    )

    assert route == "FACT", "Should route Russian command to FACT"
    assert params is not None, "Should extract parameters for FACT route"
    assert params.operation == "remember"
    assert params.member_id == str(rutherford_id)

    fact_content_lower = params.fact_content.lower()
    russian_terms = ["известен", "крокодил"]
    assert sum(1 for term in russian_terms if term in fact_content_lower) >= 1, (
        f"Fact content should preserve Russian words. Got: {params.fact_content}"
    )
    english_translations = ["known as", "also known"]
    assert not any(term in fact_content_lower for term in english_translations), (
        f"Fact content should NOT be translated. Got: {params.fact_content}"
    )
    third_person_indicators = ["он", "они"]
    assert any(pronoun in fact_content_lower for pronoun in third_person_indicators), (
        f"Should convert to third person in Russian. Got: {params.fact_content}"
    )

    response = await ctx.fact_handler.handle_request(params, ctx.guild_id)

    saved_memory = await ctx.store.get_user_facts(ctx.guild_id, rutherford_id)
    assert saved_memory is not None, "Memory should be saved"
    assert "крокодил" in saved_memory.lower(), "Saved memory should contain Russian nickname"

    response_lower = response.lower()
    russian_confirmation_terms = ["крокодил", "запомн"]
    assert any(term in response_lower for term in russian_confirmation_terms), (
        f"Confirmation should contain Russian elements. Got: {response}"
    )


async def test_end_to_end_english_still_works(ctx: FactTestContext) -> None:
    einstein_id = ctx.store.physicist_ids["Einstein"]
    english_message = f"BOT remember that <@{einstein_id}> likes chocolate"

    route, params = await ctx.ai_router.route_request(
        make_request(english_message, guild_id=ctx.guild_id), AsyncMock(return_value=[])
    )

    assert route == "FACT"
    assert params is not None
    assert params.operation == "remember"
    assert params.member_id == str(einstein_id)
    assert "chocolate" in params.fact_content.lower()
    assert "like" in params.fact_content.lower()

    await ctx.fact_handler.handle_request(params, ctx.guild_id)

    saved_memory = await ctx.store.get_user_facts(ctx.guild_id, ctx.target_user_id)
    assert saved_memory is not None
    assert "chocolate" in saved_memory.lower()
