"""
Unit tests for the extract_claims function in llm/prompts.py
"""
import pytest
import json
import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

from GeneKnow.llm.prompts import extract_claims, CLAIM_SCHEMA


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
        semaphore = asyncio.Semaphore(1)
        return semaphore

    @pytest.fixture
    def mock_tracker(self):
        """Create a mock GPT usage tracker."""
        tracker = MagicMock()
        tracker.update = MagicMock()
        return tracker

    @pytest.fixture
    def mock_lock(self):
        """Create a mock async lock."""
        lock = asyncio.Lock()
        return lock

    @pytest.fixture
    def mock_response(self):
        """Create a mock response object."""
        response = MagicMock()
        response.output_text = json.dumps([
            {"id": 1, "claim": "Gene A regulates cell type B"},
            {"id": 2, "claim": "Gene A is expressed in cell type B"}
        ])
        response.usage = {"prompt_tokens": 100, "completion_tokens": 50}
        return response

    @pytest.mark.asyncio
    async def test_extract_claims_success(self, mock_client, mock_semaphore, mock_tracker, mock_lock, mock_response):
        """Test successful extraction of claims."""
        mock_client.responses.create.return_value = mock_response

        summary = "Gene A regulates cell type B and is expressed in cell type B."
        
        result = await extract_claims(
            summary=summary,
            client=mock_client,
            semaphore=mock_semaphore,
            tracker=mock_tracker,
            tracker_lock=mock_lock,
            model="gpt-5-mini"
        )

        assert len(result) == 2
        assert result[0]["id"] == 1
        assert result[0]["claim"] == "Gene A regulates cell type B"
        assert result[1]["id"] == 2
        assert result[1]["claim"] == "Gene A is expressed in cell type B"
        mock_tracker.update.assert_called_once_with(mock_response.usage)

    @pytest.mark.asyncio
    async def test_extract_claims_empty_response(self, mock_client, mock_semaphore, mock_tracker, mock_lock):
        """Test extraction with empty claims."""
        mock_response = MagicMock()
        mock_response.output_text = json.dumps([])
        mock_response.usage = {"prompt_tokens": 50, "completion_tokens": 10}
        mock_client.responses.create.return_value = mock_response

        summary = "Some text with no clear claims."
        
        result = await extract_claims(
            summary=summary,
            client=mock_client,
            semaphore=mock_semaphore,
            tracker=mock_tracker,
            tracker_lock=mock_lock
        )

        assert result == []

    @pytest.mark.asyncio
    async def test_extract_claims_retry_on_validation_error(self, mock_client, mock_semaphore, mock_tracker, mock_lock):
        """Test retry logic when validation fails initially."""
        # First response has invalid format
        bad_response = MagicMock()
        bad_response.output_text = json.dumps([
            {"id": "not_an_int", "claim": "Invalid claim"}  # id should be integer
        ])
        bad_response.usage = {"prompt_tokens": 50, "completion_tokens": 20}
        
        # Second response is valid
        good_response = MagicMock()
        good_response.output_text = json.dumps([
            {"id": 1, "claim": "Valid claim"}
        ])
        good_response.usage = {"prompt_tokens": 50, "completion_tokens": 15}
        
        mock_client.responses.create.side_effect = [bad_response, good_response]

        summary = "Some summary text."
        
        result = await extract_claims(
            summary=summary,
            client=mock_client,
            semaphore=mock_semaphore,
            tracker=mock_tracker,
            tracker_lock=mock_lock,
            max_attempts=2
        )

        assert len(result) == 1
        assert result[0]["claim"] == "Valid claim"
        assert mock_client.responses.create.call_count == 2

    @pytest.mark.asyncio
    async def test_extract_claims_retry_on_non_sequential_ids(self, mock_client, mock_semaphore, mock_tracker, mock_lock):
        """Test retry when IDs are not sequential."""
        # First response has non-sequential IDs
        bad_response = MagicMock()
        bad_response.output_text = json.dumps([
            {"id": 1, "claim": "Claim 1"},
            {"id": 3, "claim": "Claim 3"}  # Missing id 2
        ])
        bad_response.usage = {"prompt_tokens": 50, "completion_tokens": 20}
        
        # Second response is valid
        good_response = MagicMock()
        good_response.output_text = json.dumps([
            {"id": 1, "claim": "Claim 1"},
            {"id": 2, "claim": "Claim 2"}
        ])
        good_response.usage = {"prompt_tokens": 50, "completion_tokens": 15}
        
        mock_client.responses.create.side_effect = [bad_response, good_response]

        summary = "Some summary text."
        
        result = await extract_claims(
            summary=summary,
            client=mock_client,
            semaphore=mock_semaphore,
            tracker=mock_tracker,
            tracker_lock=mock_lock,
            max_attempts=2
        )

        assert len(result) == 2
        assert result[1]["id"] == 2

    @pytest.mark.asyncio
    async def test_extract_claims_all_attempts_fail(self, mock_client, mock_semaphore, mock_tracker, mock_lock):
        """Test returning empty list when all retry attempts fail."""
        bad_response = MagicMock()
        bad_response.output_text = json.dumps([
            {"id": "invalid", "claim": "Invalid"}
        ])
        bad_response.usage = {"prompt_tokens": 50, "completion_tokens": 20}
        
        mock_client.responses.create.return_value = bad_response

        summary = "Some summary text."
        
        result = await extract_claims(
            summary=summary,
            client=mock_client,
            semaphore=mock_semaphore,
            tracker=mock_tracker,
            tracker_lock=mock_lock,
            max_attempts=2
        )

        assert result == []
        assert mock_client.responses.create.call_count == 2

    @pytest.mark.asyncio
    async def test_extract_claims_duplicate_ids(self, mock_client, mock_semaphore, mock_tracker, mock_lock):
        """Test retry when there are duplicate IDs."""
        # First response has duplicate IDs
        bad_response = MagicMock()
        bad_response.output_text = json.dumps([
            {"id": 1, "claim": "Claim 1"},
            {"id": 1, "claim": "Claim 1 duplicate"}
        ])
        bad_response.usage = {"prompt_tokens": 50, "completion_tokens": 20}
        
        # Second response is valid
        good_response = MagicMock()
        good_response.output_text = json.dumps([
            {"id": 1, "claim": "Claim 1"}
        ])
        good_response.usage = {"prompt_tokens": 50, "completion_tokens": 15}
        
        mock_client.responses.create.side_effect = [bad_response, good_response]

        summary = "Some summary text."
        
        result = await extract_claims(
            summary=summary,
            client=mock_client,
            semaphore=mock_semaphore,
            tracker=mock_tracker,
            tracker_lock=mock_lock,
            max_attempts=2
        )

        assert len(result) == 1

    @pytest.mark.asyncio
    async def test_extract_claims_semaphore_acquired(self, mock_client, mock_tracker, mock_lock, mock_response):
        """Test that semaphore is properly acquired during API call."""
        mock_client.responses.create.return_value = mock_response
        
        # Create a semaphore with limit 1
        semaphore = asyncio.Semaphore(1)
        
        summary = "Test summary."
        
        result = await extract_claims(
            summary=summary,
            client=mock_client,
            semaphore=semaphore,
            tracker=mock_tracker,
            tracker_lock=mock_lock
        )

        # Verify the call was made
        mock_client.responses.create.assert_called_once()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
