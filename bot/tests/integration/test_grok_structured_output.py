from grok_client import GrokClient
from schemas import YesNo


async def test_structured_output_with_grounding(grok_client: GrokClient) -> None:
    message = "Is Python a programming language?"

    result = await grok_client.generate_content(message=message, enable_grounding=True, response_schema=YesNo)

    assert isinstance(result, YesNo)
    assert result.answer == "YES"
