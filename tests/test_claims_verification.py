"""
Unit tests for the verify_claims_against_passages and verify_claims_against_passage functions
"""
import pytest
import json
import asyncio
import pandas as pd
from unittest.mock import AsyncMock, MagicMock, patch

from GeneKnow.llm.prompts import (
    verify_claims_against_passage,
    verify_claims_against_passages
)


class TestVerifyClaimsAgainstPassage:
    """Test cases for verify_claims_against_passage function."""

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
    def sample_claims(self):
        """Create sample claims for testing."""
        return [
            {"id": 1, "claim": "Gene A regulates cell type B"},
            {"id": 2, "claim": "Gene A is expressed in tissue X"}
        ]

    @pytest.fixture
    def mock_verification_response(self):
        """Create a mock verification response."""
        response = MagicMock()
        response.output_text = json.dumps([
            {"id": 1, "support": "yes", "new": "", "cmt": ""},
            {"id": 2, "support": "no", "new": "", "cmt": ""}
        ])
        response.usage = {"prompt_tokens": 100, "completion_tokens": 50}
        return response

    @pytest.mark.asyncio
    async def test_verify_single_passage_success(self, mock_client, mock_semaphore, mock_tracker, mock_lock, 
                                                  sample_claims, mock_verification_response):
        """Test successful verification of claims against a single passage."""
        mock_client.responses.create.return_value = mock_verification_response

        passage = "Gene A regulates cell type B but is not expressed in tissue X."
        
        result = await verify_claims_against_passage(
            claims=sample_claims,
            passage=passage,
            client=mock_client,
            semaphore=mock_semaphore,
            tracker=mock_tracker,
            tracker_lock=mock_lock
        )

        assert len(result) == 2
        assert result[0]["id"] == 1
        assert result[0]["support"] == "yes"
        assert result[1]["support"] == "no"
        mock_tracker.update.assert_called_once()

    @pytest.mark.asyncio
    async def test_verify_with_modifications(self, mock_client, mock_semaphore, mock_tracker, mock_lock, sample_claims):
        """Test verification when some claims need modification."""
        mock_response = MagicMock()
        mock_response.output_text = json.dumps([
            {"id": 1, "support": "yes", "new": "", "cmt": ""},
            {"id": 2, "support": "yes", "new": "Gene A is expressed in tissue X during development", 
             "cmt": "Passage mentions developmental stage"}
        ])
        mock_response.usage = {"prompt_tokens": 100, "completion_tokens": 50}
        mock_client.responses.create.return_value = mock_response

        passage = "Gene A regulates cell type B. Gene A is expressed in tissue X during development."
        
        result = await verify_claims_against_passage(
            claims=sample_claims,
            passage=passage,
            client=mock_client,
            semaphore=mock_semaphore,
            tracker=mock_tracker,
            tracker_lock=mock_lock
        )

        assert result[1]["support"] == "yes"
        assert "during development" in result[1]["new"]
        assert result[1]["cmt"] != ""

    @pytest.mark.asyncio
    async def test_verify_retry_on_validation_error(self, mock_client, mock_semaphore, mock_tracker, mock_lock, sample_claims):
        """Test retry when validation fails initially."""
        # First response has missing required fields
        bad_response = MagicMock()
        bad_response.output_text = json.dumps([
            {"id": 1, "support": "yes"}  # Missing 'new' and 'cmt' fields
        ])
        bad_response.usage = {"prompt_tokens": 50, "completion_tokens": 20}
        
        # Second response is valid
        good_response = MagicMock()
        good_response.output_text = json.dumps([
            {"id": 1, "support": "yes", "new": "", "cmt": ""},
            {"id": 2, "support": "no", "new": "", "cmt": ""}
        ])
        good_response.usage = {"prompt_tokens": 50, "completion_tokens": 20}
        
        mock_client.responses.create.side_effect = [bad_response, good_response]

        passage = "Some passage text."
        
        result = await verify_claims_against_passage(
            claims=sample_claims,
            passage=passage,
            client=mock_client,
            semaphore=mock_semaphore,
            tracker=mock_tracker,
            tracker_lock=mock_lock,
            max_attempts=2
        )

        assert len(result) == 2
        assert mock_client.responses.create.call_count == 2

    @pytest.mark.asyncio
    async def test_verify_retry_on_mismatched_length(self, mock_client, mock_semaphore, mock_tracker, mock_lock, sample_claims):
        """Test retry when verification report has different number of claims."""
        # First response has wrong number of entries
        bad_response = MagicMock()
        bad_response.output_text = json.dumps([
            {"id": 1, "support": "yes", "new": "", "cmt": ""}
            # Missing entry for claim 2
        ])
        bad_response.usage = {"prompt_tokens": 50, "completion_tokens": 15}
        
        # Second response is valid
        good_response = MagicMock()
        good_response.output_text = json.dumps([
            {"id": 1, "support": "yes", "new": "", "cmt": ""},
            {"id": 2, "support": "no", "new": "", "cmt": ""}
        ])
        good_response.usage = {"prompt_tokens": 50, "completion_tokens": 20}
        
        mock_client.responses.create.side_effect = [bad_response, good_response]

        passage = "Some passage text."
        
        result = await verify_claims_against_passage(
            claims=sample_claims,
            passage=passage,
            client=mock_client,
            semaphore=mock_semaphore,
            tracker=mock_tracker,
            tracker_lock=mock_lock,
            max_attempts=2
        )

        assert len(result) == 2

    @pytest.mark.asyncio
    async def test_verify_all_attempts_fail(self, mock_client, mock_semaphore, mock_tracker, mock_lock, sample_claims):
        """Test returning empty list when all retry attempts fail."""
        bad_response = MagicMock()
        bad_response.output_text = json.dumps([
            {"id": 1, "support": "invalid_value", "new": "", "cmt": ""}
        ])
        bad_response.usage = {"prompt_tokens": 50, "completion_tokens": 20}
        
        mock_client.responses.create.return_value = bad_response

        passage = "Some passage text."
        
        result = await verify_claims_against_passage(
            claims=sample_claims,
            passage=passage,
            client=mock_client,
            semaphore=mock_semaphore,
            tracker=mock_tracker,
            tracker_lock=mock_lock,
            max_attempts=2
        )

        assert result == []

    @pytest.mark.asyncio
    async def test_verify_non_sequential_ids(self, mock_client, mock_semaphore, mock_tracker, mock_lock, sample_claims):
        """Test retry when IDs are not sequential."""
        # First response has non-sequential IDs
        bad_response = MagicMock()
        bad_response.output_text = json.dumps([
            {"id": 1, "support": "yes", "new": "", "cmt": ""},
            {"id": 5, "support": "no", "new": "", "cmt": ""}
        ])
        bad_response.usage = {"prompt_tokens": 50, "completion_tokens": 20}
        
        # Second response is valid
        good_response = MagicMock()
        good_response.output_text = json.dumps([
            {"id": 1, "support": "yes", "new": "", "cmt": ""},
            {"id": 2, "support": "no", "new": "", "cmt": ""}
        ])
        good_response.usage = {"prompt_tokens": 50, "completion_tokens": 20}
        
        mock_client.responses.create.side_effect = [bad_response, good_response]

        passage = "Some passage text."
        
        result = await verify_claims_against_passage(
            claims=sample_claims,
            passage=passage,
            client=mock_client,
            semaphore=mock_semaphore,
            tracker=mock_tracker,
            tracker_lock=mock_lock,
            max_attempts=2
        )

        assert len(result) == 2


class TestVerifyClaimsAgainstPassages:
    """Test cases for verify_claims_against_passages function."""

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
        semaphore = asyncio.Semaphore(2)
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
    def sample_claims(self):
        """Create sample claims for testing."""
        return [
            {"id": 1, "claim": "Gene A regulates cell type B"}
        ]

    @pytest.fixture
    def sample_passages(self):
        """Create sample passages as a pandas Series."""
        return pd.Series([
            "Passage 1 about Gene A.",
            "Passage 2 about cell type B."
        ])

    @pytest.mark.asyncio
    async def test_verify_multiple_passages(self, mock_client, mock_semaphore, mock_tracker, mock_lock,
                                           sample_claims, sample_passages):
        """Test verification against multiple passages."""
        # Mock responses for each passage
        response1 = MagicMock()
        response1.output_text = json.dumps([
            {"id": 1, "support": "yes", "new": "", "cmt": ""}
        ])
        response1.usage = {"prompt_tokens": 50, "completion_tokens": 15}
        
        response2 = MagicMock()
        response2.output_text = json.dumps([
            {"id": 1, "support": "yes", "new": "", "cmt": ""}
        ])
        response2.usage = {"prompt_tokens": 50, "completion_tokens": 15}
        
        mock_client.responses.create.side_effect = [response1, response2]

        result = await verify_claims_against_passages(
            claims=sample_claims,
            passages=sample_passages,
            client=mock_client,
            semaphore=mock_semaphore,
            tracker=mock_tracker,
            tracker_lock=mock_lock
        )

        assert len(result) == 2  # One report per passage
        assert result[0][0]["support"] == "yes"
        assert result[1][0]["support"] == "yes"
        assert mock_client.responses.create.call_count == 2

    @pytest.mark.asyncio
    async def test_verify_passages_one_fails(self, mock_client, mock_semaphore, mock_tracker, mock_lock,
                                            sample_claims, sample_passages):
        """Test that verification returns empty list if any passage verification fails."""
        # First passage succeeds
        response1 = MagicMock()
        response1.output_text = json.dumps([
            {"id": 1, "support": "yes", "new": "", "cmt": ""}
        ])
        response1.usage = {"prompt_tokens": 50, "completion_tokens": 15}
        
        # Second passage fails (invalid response format)
        response2 = MagicMock()
        response2.output_text = json.dumps([
            {"id": 1, "support": "invalid", "new": "", "cmt": ""}
        ])
        response2.usage = {"prompt_tokens": 50, "completion_tokens": 15}
        
        mock_client.responses.create.side_effect = [response1, response2, response2]  # 2 attempts for second passage

        result = await verify_claims_against_passages(
            claims=sample_claims,
            passages=sample_passages,
            client=mock_client,
            semaphore=mock_semaphore,
            tracker=mock_tracker,
            tracker_lock=mock_lock
        )

        assert result == []

    @pytest.mark.asyncio
    async def test_verify_empty_passages(self, mock_client, mock_semaphore, mock_tracker, mock_lock, sample_claims):
        """Test verification with empty passages series."""
        empty_passages = pd.Series([])

        result = await verify_claims_against_passages(
            claims=sample_claims,
            passages=empty_passages,
            client=mock_client,
            semaphore=mock_semaphore,
            tracker=mock_tracker,
            tracker_lock=mock_lock
        )

        assert result == []

    @pytest.mark.asyncio
    async def test_verify_single_passage(self, mock_client, mock_semaphore, mock_tracker, mock_lock,
                                        sample_claims):
        """Test verification with a single passage."""
        single_passage = pd.Series(["Single passage text."])
        
        response = MagicMock()
        response.output_text = json.dumps([
            {"id": 1, "support": "yes", "new": "", "cmt": ""}
        ])
        response.usage = {"prompt_tokens": 50, "completion_tokens": 15}
        
        mock_client.responses.create.return_value = response

        result = await verify_claims_against_passages(
            claims=sample_claims,
            passages=single_passage,
            client=mock_client,
            semaphore=mock_semaphore,
            tracker=mock_tracker,
            tracker_lock=mock_lock
        )

        assert len(result) == 1
        assert len(result[0]) == 1
        assert result[0][0]["support"] == "yes"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
