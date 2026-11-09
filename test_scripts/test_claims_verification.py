"""
Unit tests for verify_claims_against_passage and verify_claims_against_passages.
"""
import asyncio
import json
from unittest.mock import AsyncMock, MagicMock

import pandas as pd
import pytest

from geneknow.llm.prompts import (
    VERI_SCHEMA,
    verify_claims_against_passage,
    verify_claims_against_passages,
)


def make_response(payload):
    """Create a mock response object with a JSON payload."""
    response = MagicMock()
    response.output_text = payload if isinstance(payload, str) else json.dumps(payload)
    response.usage = {"input_tokens": 100, "output_tokens": 50}
    return response


def reports(*items):
    return {"reports": list(items)}


class TestVerifyClaimsAgainstPassage:
    """Test cases for verify_claims_against_passage."""

    @pytest.fixture
    def mock_client(self):
        client = MagicMock()
        client.responses = MagicMock()
        client.responses.create = AsyncMock()
        return client

    @pytest.fixture
    def mock_semaphore(self):
        return asyncio.Semaphore(1)

    @pytest.fixture
    def mock_tracker(self):
        tracker = MagicMock()
        tracker.update = MagicMock()
        return tracker

    @pytest.fixture
    def mock_lock(self):
        return asyncio.Lock()

    @pytest.fixture
    def sample_claims(self):
        return [
            {"id": 1, "claim": "Gene A regulates cell type B"},
            {"id": 2, "claim": "Gene A is expressed in tissue X"},
        ]

    @pytest.fixture
    def mock_verification_response(self):
        return make_response(reports(
            {"id": 1, "flag": "yes", "new": ""},
            {"id": 2, "flag": "no", "new": ""},
        ))

    @pytest.mark.asyncio
    async def test_verify_single_passage_success(
        self,
        mock_client,
        mock_semaphore,
        mock_tracker,
        mock_lock,
        sample_claims,
        mock_verification_response,
    ):
        mock_client.responses.create.return_value = mock_verification_response

        result = await verify_claims_against_passage(
            claims=sample_claims,
            passage="Gene A regulates cell type B but is not expressed in tissue X.",
            client=mock_client,
            semaphore=mock_semaphore,
            tracker=mock_tracker,
            tracker_lock=mock_lock,
        )

        assert result == [
            {"id": 1, "flag": "yes", "new": ""},
            {"id": 2, "flag": "no", "new": ""},
        ]
        mock_tracker.update.assert_called_once()

    @pytest.mark.asyncio
    async def test_verify_with_modifications(
        self, mock_client, mock_semaphore, mock_tracker, mock_lock, sample_claims
    ):
        mock_client.responses.create.return_value = make_response(reports(
            {"id": 1, "flag": "yes", "new": ""},
            {
                "id": 2,
                "flag": "partial",
                "new": "Gene A is expressed in tissue X during development",
            },
        ))

        result = await verify_claims_against_passage(
            claims=sample_claims,
            passage="Gene A regulates cell type B. Gene A is expressed in tissue X during development.",
            client=mock_client,
            semaphore=mock_semaphore,
            tracker=mock_tracker,
            tracker_lock=mock_lock,
        )

        assert result[1]["flag"] == "partial"
        assert "during development" in result[1]["new"]

    @pytest.mark.asyncio
    async def test_verify_retry_on_validation_error(
        self, mock_client, mock_semaphore, mock_tracker, mock_lock, sample_claims
    ):
        bad_response = make_response(reports({"id": 1, "flag": "yes"}))
        good_response = make_response(reports(
            {"id": 1, "flag": "yes", "new": ""},
            {"id": 2, "flag": "no", "new": ""},
        ))
        mock_client.responses.create.side_effect = [bad_response, good_response]

        result = await verify_claims_against_passage(
            claims=sample_claims,
            passage="Some passage text.",
            client=mock_client,
            semaphore=mock_semaphore,
            tracker=mock_tracker,
            tracker_lock=mock_lock,
            max_attempts=2,
        )

        assert len(result) == 2
        assert mock_client.responses.create.call_count == 2

    @pytest.mark.asyncio
    async def test_verify_retry_on_mismatched_length(
        self, mock_client, mock_semaphore, mock_tracker, mock_lock, sample_claims
    ):
        bad_response = make_response(reports({"id": 1, "flag": "yes", "new": ""}))
        good_response = make_response(reports(
            {"id": 1, "flag": "yes", "new": ""},
            {"id": 2, "flag": "no", "new": ""},
        ))
        mock_client.responses.create.side_effect = [bad_response, good_response]

        result = await verify_claims_against_passage(
            claims=sample_claims,
            passage="Some passage text.",
            client=mock_client,
            semaphore=mock_semaphore,
            tracker=mock_tracker,
            tracker_lock=mock_lock,
            max_attempts=2,
        )

        assert len(result) == 2

    @pytest.mark.asyncio
    async def test_verify_all_attempts_fail(
        self, mock_client, mock_semaphore, mock_tracker, mock_lock, sample_claims
    ):
        bad_response = make_response(reports({"id": 1, "flag": "invalid", "new": ""}))
        mock_client.responses.create.return_value = bad_response

        result = await verify_claims_against_passage(
            claims=sample_claims,
            passage="Some passage text.",
            client=mock_client,
            semaphore=mock_semaphore,
            tracker=mock_tracker,
            tracker_lock=mock_lock,
            max_attempts=2,
        )

        assert result == []

    @pytest.mark.asyncio
    async def test_verify_non_sequential_ids(
        self, mock_client, mock_semaphore, mock_tracker, mock_lock, sample_claims
    ):
        bad_response = make_response(reports(
            {"id": 1, "flag": "yes", "new": ""},
            {"id": 5, "flag": "no", "new": ""},
        ))
        good_response = make_response(reports(
            {"id": 1, "flag": "yes", "new": ""},
            {"id": 2, "flag": "no", "new": ""},
        ))
        mock_client.responses.create.side_effect = [bad_response, good_response]

        result = await verify_claims_against_passage(
            claims=sample_claims,
            passage="Some passage text.",
            client=mock_client,
            semaphore=mock_semaphore,
            tracker=mock_tracker,
            tracker_lock=mock_lock,
            max_attempts=2,
        )

        assert len(result) == 2

    @pytest.mark.asyncio
    async def test_verify_uses_structured_output(
        self,
        mock_client,
        mock_semaphore,
        mock_tracker,
        mock_lock,
        sample_claims,
        mock_verification_response,
    ):
        mock_client.responses.create.return_value = mock_verification_response

        await verify_claims_against_passage(
            claims=sample_claims,
            passage="Some passage text.",
            client=mock_client,
            semaphore=mock_semaphore,
            tracker=mock_tracker,
            tracker_lock=mock_lock,
        )

        kwargs = mock_client.responses.create.call_args.kwargs
        assert kwargs["store"] is False
        assert kwargs["text"]["format"]["schema"] is VERI_SCHEMA
        assert kwargs["text"]["format"]["strict"] is True


class TestVerifyClaimsAgainstPassages:
    """Test cases for verify_claims_against_passages."""

    @pytest.fixture
    def mock_client(self):
        client = MagicMock()
        client.responses = MagicMock()
        client.responses.create = AsyncMock()
        return client

    @pytest.fixture
    def mock_semaphore(self):
        return asyncio.Semaphore(2)

    @pytest.fixture
    def mock_tracker(self):
        tracker = MagicMock()
        tracker.update = MagicMock()
        return tracker

    @pytest.fixture
    def mock_lock(self):
        return asyncio.Lock()

    @pytest.fixture
    def sample_claims(self):
        return [{"id": 1, "claim": "Gene A regulates cell type B"}]

    @pytest.fixture
    def sample_passages(self):
        return pd.Series([
            "Passage 1 about Gene A.",
            "Passage 2 about cell type B.",
        ])

    @pytest.mark.asyncio
    async def test_verify_multiple_passages(
        self,
        mock_client,
        mock_semaphore,
        mock_tracker,
        mock_lock,
        sample_claims,
        sample_passages,
    ):
        response1 = make_response(reports({"id": 1, "flag": "yes", "new": ""}))
        response2 = make_response(reports({"id": 1, "flag": "yes", "new": ""}))
        mock_client.responses.create.side_effect = [response1, response2]

        result = await verify_claims_against_passages(
            claims=sample_claims,
            passages=sample_passages,
            client=mock_client,
            semaphore=mock_semaphore,
            tracker=mock_tracker,
            tracker_lock=mock_lock,
        )

        assert len(result) == 2
        assert result[0][0]["flag"] == "yes"
        assert result[1][0]["flag"] == "yes"
        assert mock_client.responses.create.call_count == 2

    @pytest.mark.asyncio
    async def test_verify_passages_one_fails(
        self,
        mock_client,
        mock_semaphore,
        mock_tracker,
        mock_lock,
        sample_claims,
        sample_passages,
    ):
        response1 = make_response(reports({"id": 1, "flag": "yes", "new": ""}))
        response2 = make_response(reports({"id": 1, "flag": "invalid", "new": ""}))
        mock_client.responses.create.side_effect = [response1, response2, response2]

        result = await verify_claims_against_passages(
            claims=sample_claims,
            passages=sample_passages,
            client=mock_client,
            semaphore=mock_semaphore,
            tracker=mock_tracker,
            tracker_lock=mock_lock,
        )

        assert result == []

    @pytest.mark.asyncio
    async def test_verify_empty_passages(
        self, mock_client, mock_semaphore, mock_tracker, mock_lock, sample_claims
    ):
        result = await verify_claims_against_passages(
            claims=sample_claims,
            passages=pd.Series([]),
            client=mock_client,
            semaphore=mock_semaphore,
            tracker=mock_tracker,
            tracker_lock=mock_lock,
        )

        assert result == []

    @pytest.mark.asyncio
    async def test_verify_single_passage(
        self, mock_client, mock_semaphore, mock_tracker, mock_lock, sample_claims
    ):
        mock_client.responses.create.return_value = make_response(
            reports({"id": 1, "flag": "yes", "new": ""})
        )

        result = await verify_claims_against_passages(
            claims=sample_claims,
            passages=pd.Series(["Single passage text."]),
            client=mock_client,
            semaphore=mock_semaphore,
            tracker=mock_tracker,
            tracker_lock=mock_lock,
        )

        assert len(result) == 1
        assert result[0][0]["flag"] == "yes"


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
