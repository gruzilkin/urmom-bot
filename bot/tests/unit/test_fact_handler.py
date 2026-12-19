from unittest.mock import AsyncMock, Mock

import pytest

from fact_handler import FactHandler
from gemma_client import GemmaClient
from null_telemetry import NullTelemetry
from schemas import FactParams, MemoryForget, MemoryUpdate
from store import Store


@pytest.fixture
def mock_ai_client() -> Mock:
    return Mock(spec=GemmaClient)


@pytest.fixture
def mock_store() -> Mock:
    mock_store = Mock(spec=Store)
    mock_store.get_user_facts = AsyncMock(return_value=None)
    mock_store.save_user_facts = AsyncMock()
    return mock_store


@pytest.fixture
def fact_handler(mock_ai_client: Mock, mock_store: Mock, telemetry: NullTelemetry) -> FactHandler:
    return FactHandler(
        ai_client=mock_ai_client,
        store=mock_store,
        telemetry=telemetry,
    )


async def test_remember_fact_for_new_user(mock_ai_client: Mock, fact_handler: FactHandler, mock_store: Mock) -> None:
    # Arrange
    params = FactParams(
        operation="remember",
        member_id="12345",
        fact_content="they like chocolate",
        language_code="en",
        language_name="English",
    )
    mock_ai_client.generate_content = AsyncMock(
        return_value=MemoryUpdate(
            updated_memory="they like chocolate", confirmation_message="I'll remember that they like chocolate."
        )
    )

    # Act
    response = await fact_handler.handle_request(params, guild_id=67890)

    # Assert
    assert response == "I'll remember that they like chocolate."
    mock_store.get_user_facts.assert_awaited_once_with(67890, 12345)
    mock_store.save_user_facts.assert_awaited_once_with(67890, 12345, "they like chocolate")
    # AI call now needed for confirmation message generation
    mock_ai_client.generate_content.assert_called_once()


async def test_remember_fact_with_existing_memory(
    mock_store: Mock, mock_ai_client: Mock, fact_handler: FactHandler
) -> None:
    # Arrange
    params = FactParams(
        operation="remember",
        member_id="12345",
        fact_content="they are a developer",
        language_code="en",
        language_name="English",
    )
    mock_store.get_user_facts.return_value = "they like chocolate"
    # Set up mock to return merging response
    mock_ai_client.generate_content = AsyncMock(
        return_value=MemoryUpdate(
            updated_memory="they like chocolate and they are a developer",
            confirmation_message="I'll remember that they are a developer.",
        )
    )

    # Act
    response = await fact_handler.handle_request(params, guild_id=67890)

    # Assert
    assert response == "I'll remember that they are a developer."
    mock_store.save_user_facts.assert_awaited_once_with(67890, 12345, "they like chocolate and they are a developer")
    # Expect one AI call for merging
    mock_ai_client.generate_content.assert_called_once()


async def test_forget_fact_not_found(mock_store: Mock, mock_ai_client: Mock, fact_handler: FactHandler) -> None:
    # Arrange
    params = FactParams(
        operation="forget",
        member_id="12345",
        fact_content="they dislike broccoli",
        language_code="en",
        language_name="English",
    )
    mock_store.get_user_facts.return_value = "they like chocolate"
    # Set up mock to return forget operation response
    mock_ai_client.generate_content = AsyncMock(
        return_value=MemoryForget(
            updated_memory="they like chocolate",
            fact_found=False,
            confirmation_message="I couldn't find that information about broccoli in my memory.",
        )
    )

    # Act
    response = await fact_handler.handle_request(params, guild_id=67890)

    # Assert
    assert response == "I couldn't find that information about broccoli in my memory."
    mock_store.save_user_facts.assert_not_awaited()
    # Expect one AI call for forget operation
    mock_ai_client.generate_content.assert_called_once()


async def test_forget_fact_found(mock_store: Mock, mock_ai_client: Mock, fact_handler: FactHandler) -> None:
    # Arrange
    params = FactParams(
        operation="forget",
        member_id="12345",
        fact_content="they like chocolate",
        language_code="en",
        language_name="English",
    )
    mock_store.get_user_facts.return_value = "they like chocolate and they are a developer"
    # Set up mock to return forget operation response
    mock_ai_client.generate_content = AsyncMock(
        return_value=MemoryForget(
            updated_memory="they are a developer",
            fact_found=True,
            confirmation_message="I've forgotten that they like chocolate.",
        )
    )

    # Act
    response = await fact_handler.handle_request(params, guild_id=67890)

    # Assert
    assert response == "I've forgotten that they like chocolate."
    mock_store.save_user_facts.assert_awaited_once_with(67890, 12345, "they are a developer")
    # Expect one AI call for forget operation
    mock_ai_client.generate_content.assert_called_once()


async def test_handle_request_with_unresolvable_user(fact_handler: FactHandler, mock_store: Mock) -> None:
    # Arrange
    params = FactParams(
        operation="remember",
        member_id=None,
        fact_content="they like testing",
        language_code="en",
        language_name="English",
    )

    # Act
    response = await fact_handler.handle_request(params, guild_id=67890)

    # Assert
    assert "couldn't identify the member" in response
    mock_store.get_user_facts.assert_not_awaited()
    mock_store.save_user_facts.assert_not_awaited()
