"""Exercise structured output through Gemma's manual JSON parsing."""

from gemma_client import GemmaClient
from schemas import YesNo


async def test_structured_output_with_grounding_warning(gemma_client: GemmaClient) -> None:
    """Gemma should still generate structured output when asked to use unsupported grounding."""
    message = "Is Python a programming language?"

    result = await gemma_client.generate_content(message=message, enable_grounding=True, response_schema=YesNo)

    assert isinstance(result, YesNo)
    assert result.answer == "YES"


async def test_samples_warning(gemma_client: GemmaClient) -> None:
    """Gemma should still generate structured output when given unsupported samples."""
    message = "Is Python a programming language?"
    samples = [("Test question", "Test answer")]

    result = await gemma_client.generate_content(message=message, samples=samples, response_schema=YesNo)

    assert isinstance(result, YesNo)
    assert result.answer == "YES"
