"""
Unit tests for the extract_claims function in llm/prompts.py
"""
import asyncio
import json
from unittest.mock import AsyncMock, MagicMock

import pytest

from geneknow.llm.prompts import CLAIM_SCHEMA, extract_claims


def make_response(payload):
    """Create a mock response object with a JSON payload."""
    response = MagicMock()
    response.output_text = payload if isinstance(payload, str) else json.dumps(payload)
    response.usage = {"input_tokens": 100, "output_tokens": 50}
    return response


class TestExtractClaims:
    """Test cases for the extract_claims function."""

    @pytest.fixture
    def mock_client(self):
        """Create a mock AsyncOpenAI client."""
        client = MagicMock()
        client.responses = MagicMock()
        client.responses.create = AsyncMock()
        return client

    @pytest.fixture
    def mock_semaphore(self):
        """Create a mock semaphore."""
        return asyncio.Semaphore(1)

    @pytest.fixture
    def mock_tracker(self):
        """Create a mock GPT usage tracker."""
        tracker = MagicMock()
        tracker.update = MagicMock()
        return tracker

    @pytest.fixture
    def mock_lock(self):
        """Create a mock async lock."""
        return asyncio.Lock()

    @pytest.fixture
    def mock_response(self):
        """Create a mock response object with wrapped claims."""
        return make_response({
            "claims": [
                {"id": 1, "claim": "Gene A regulates cell type B"},
                {"id": 2, "claim": "Gene A is expressed in cell type B"},
            ]
        })

    @pytest.mark.asyncio
    async def test_extract_claims_success(
        self, mock_client, mock_semaphore, mock_tracker, mock_lock, mock_response
    ):
        """Test successful extraction of claims."""
        mock_client.responses.create.return_value = mock_response

        result = await extract_claims(
            summary="Gene A regulates cell type B and is expressed in cell type B.",
            client=mock_client,
            semaphore=mock_semaphore,
            tracker=mock_tracker,
            tracker_lock=mock_lock,
            model="gpt-5-mini",
        )

        assert result == [
            {"id": 1, "claim": "Gene A regulates cell type B"},
            {"id": 2, "claim": "Gene A is expressed in cell type B"},
        ]
        mock_tracker.update.assert_called_once_with(mock_response.usage)

    @pytest.mark.asyncio
    async def test_extract_claims_empty_response(
        self, mock_client, mock_semaphore, mock_tracker, mock_lock
    ):
        """Test extraction with an empty claims array."""
        mock_client.responses.create.return_value = make_response({"claims": []})

        result = await extract_claims(
            summary="Some text with no clear claims.",
            client=mock_client,
            semaphore=mock_semaphore,
            tracker=mock_tracker,
            tracker_lock=mock_lock,
        )

        assert result == []

    @pytest.mark.asyncio
    async def test_extract_claims_retry_on_validation_error(
        self, mock_client, mock_semaphore, mock_tracker, mock_lock
    ):
        """Test retry logic when the first response fails schema validation."""
        bad_response = make_response({"claims": [{"id": "not_an_int", "claim": "Invalid claim"}]})
        good_response = make_response({"claims": [{"id": 1, "claim": "Valid claim"}]})
        mock_client.responses.create.side_effect = [bad_response, good_response]

        result = await extract_claims(
            summary="Some summary text.",
            client=mock_client,
            semaphore=mock_semaphore,
            tracker=mock_tracker,
            tracker_lock=mock_lock,
            max_attempts=2,
        )

        assert result == [{"id": 1, "claim": "Valid claim"}]
        assert mock_client.responses.create.call_count == 2

    @pytest.mark.asyncio
    async def test_extract_claims_retry_on_non_sequential_ids(
        self, mock_client, mock_semaphore, mock_tracker, mock_lock
    ):
        """Test retry when IDs are not sequential."""
        bad_response = make_response({
            "claims": [
                {"id": 1, "claim": "Claim 1"},
                {"id": 3, "claim": "Claim 3"},
            ]
        })
        good_response = make_response({
            "claims": [
                {"id": 1, "claim": "Claim 1"},
                {"id": 2, "claim": "Claim 2"},
            ]
        })
        mock_client.responses.create.side_effect = [bad_response, good_response]

        result = await extract_claims(
            summary="Some summary text.",
            client=mock_client,
            semaphore=mock_semaphore,
            tracker=mock_tracker,
            tracker_lock=mock_lock,
            max_attempts=2,
        )

        assert len(result) == 2
        assert result[1]["id"] == 2

    @pytest.mark.asyncio
    async def test_extract_claims_all_attempts_fail(
        self, mock_client, mock_semaphore, mock_tracker, mock_lock
    ):
        """Test returning an empty list when all retry attempts fail."""
        bad_response = make_response({"claims": [{"id": "invalid", "claim": "Invalid"}]})
        mock_client.responses.create.return_value = bad_response

        result = await extract_claims(
            summary="Some summary text.",
            client=mock_client,
            semaphore=mock_semaphore,
            tracker=mock_tracker,
            tracker_lock=mock_lock,
            max_attempts=2,
        )

        assert result == []
        assert mock_client.responses.create.call_count == 2

    @pytest.mark.asyncio
    async def test_extract_claims_duplicate_ids(
        self, mock_client, mock_semaphore, mock_tracker, mock_lock
    ):
        """Test retry when there are duplicate IDs."""
        bad_response = make_response({
            "claims": [
                {"id": 1, "claim": "Claim 1"},
                {"id": 1, "claim": "Claim 1 duplicate"},
            ]
        })
        good_response = make_response({"claims": [{"id": 1, "claim": "Claim 1"}]})
        mock_client.responses.create.side_effect = [bad_response, good_response]

        result = await extract_claims(
            summary="Some summary text.",
            client=mock_client,
            semaphore=mock_semaphore,
            tracker=mock_tracker,
            tracker_lock=mock_lock,
            max_attempts=2,
        )

        assert result == [{"id": 1, "claim": "Claim 1"}]

    @pytest.mark.asyncio
    async def test_extract_claims_retry_on_non_json(
        self, mock_client, mock_semaphore, mock_tracker, mock_lock
    ):
        """Test retry when the response is not valid JSON."""
        good_response = make_response({"claims": [{"id": 1, "claim": "Valid claim"}]})
        mock_client.responses.create.side_effect = [
            make_response("not json"),
            good_response,
        ]

        result = await extract_claims(
            summary="Some summary text.",
            client=mock_client,
            semaphore=mock_semaphore,
            tracker=mock_tracker,
            tracker_lock=mock_lock,
            max_attempts=2,
        )

        assert result == [{"id": 1, "claim": "Valid claim"}]
        assert mock_client.responses.create.call_count == 2

    @pytest.mark.asyncio
    async def test_extract_claims_accepts_fenced_json(
        self, mock_client, mock_semaphore, mock_tracker, mock_lock
    ):
        """Test that Markdown-fenced JSON is parsed."""
        fenced = "```json\n" + json.dumps({"claims": [{"id": 1, "claim": "Claim"}]}) + "\n```"
        mock_client.responses.create.return_value = make_response(fenced)

        result = await extract_claims(
            summary="Some summary text.",
            client=mock_client,
            semaphore=mock_semaphore,
            tracker=mock_tracker,
            tracker_lock=mock_lock,
        )

        assert result == [{"id": 1, "claim": "Claim"}]

    @pytest.mark.asyncio
    async def test_extract_claims_uses_structured_output(
        self, mock_client, mock_semaphore, mock_tracker, mock_lock, mock_response
    ):
        """Test that the request enables storage-off and the claims schema."""
        mock_client.responses.create.return_value = mock_response

        await extract_claims(
            summary="Some summary text.",
            client=mock_client,
            semaphore=mock_semaphore,
            tracker=mock_tracker,
            tracker_lock=mock_lock,
        )

        kwargs = mock_client.responses.create.call_args.kwargs
        assert kwargs["store"] is False
        assert kwargs["text"]["format"] == {
            "type": "json_schema",
            "name": "claims",
            "schema": CLAIM_SCHEMA,
            "strict": True,
        }

    @pytest.mark.asyncio
    async def test_extract_claims_semaphore_acquired(
        self, mock_client, mock_tracker, mock_lock, mock_response
    ):
        """Test that the API call is made under the semaphore."""
        mock_client.responses.create.return_value = mock_response
        semaphore = asyncio.Semaphore(1)

        await extract_claims(
            summary="Test summary.",
            client=mock_client,
            semaphore=semaphore,
            tracker=mock_tracker,
            tracker_lock=mock_lock,
        )

        mock_client.responses.create.assert_called_once()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
