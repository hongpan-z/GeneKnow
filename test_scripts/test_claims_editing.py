"""
Unit tests for apply_revisions_to_summary in llm/prompts.py.
"""
import asyncio
from unittest.mock import AsyncMock, MagicMock

import pytest

from geneknow.llm.prompts import apply_revisions_to_summary


def make_response(text):
    response = MagicMock()
    response.output_text = text
    response.usage = {"input_tokens": 50, "output_tokens": 15}
    return response


class TestApplyRevisionsToSummary:
    """Test cases for apply_revisions_to_summary."""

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

    @pytest.mark.asyncio
    async def test_no_revisions_returns_original(
        self, mock_client, mock_semaphore, mock_tracker, mock_lock
    ):
        summary = "Gene A regulates cell type B."

        result = await apply_revisions_to_summary(
            summary=summary,
            revision_list=[],
            client=mock_client,
            semaphore=mock_semaphore,
            tracker=mock_tracker,
            tracker_lock=mock_lock,
        )

        assert result == summary
        mock_client.responses.create.assert_not_called()

    @pytest.mark.asyncio
    async def test_applies_deletion(
        self, mock_client, mock_semaphore, mock_tracker, mock_lock
    ):
        summary = "Gene A regulates cell type B and is expressed in tissue X."
        revision_list = [
            {"id": 2, "old": "Gene A is expressed in tissue X", "new": ""}
        ]
        mock_client.responses.create.return_value = make_response(
            "Gene A regulates cell type B."
        )

        result = await apply_revisions_to_summary(
            summary=summary,
            revision_list=revision_list,
            client=mock_client,
            semaphore=mock_semaphore,
            tracker=mock_tracker,
            tracker_lock=mock_lock,
        )

        assert result == "Gene A regulates cell type B."
        mock_client.responses.create.assert_called_once()
        mock_tracker.update.assert_called_once()

    @pytest.mark.asyncio
    async def test_applies_multiple_revisions(
        self, mock_client, mock_semaphore, mock_tracker, mock_lock
    ):
        summary = "Gene A regulates cell type B and promotes differentiation."
        revision_list = [
            {
                "id": 1,
                "old": "Gene A regulates cell type B",
                "new": "Gene A regulates cell type B during development",
            },
            {
                "id": 3,
                "old": "Gene A promotes differentiation",
                "new": "Gene A promotes differentiation in neural tissue",
            },
        ]
        mock_client.responses.create.return_value = make_response(
            "Gene A regulates cell type B during development and promotes "
            "differentiation in neural tissue."
        )

        result = await apply_revisions_to_summary(
            summary=summary,
            revision_list=revision_list,
            client=mock_client,
            semaphore=mock_semaphore,
            tracker=mock_tracker,
            tracker_lock=mock_lock,
        )

        assert "during development" in result
        assert "neural tissue" in result

    @pytest.mark.asyncio
    async def test_request_includes_text_and_revisions(
        self, mock_client, mock_semaphore, mock_tracker, mock_lock
    ):
        summary = "Original summary text."
        revision_list = [
            {"id": 1, "old": "Original claim", "new": "Revised claim"}
        ]
        mock_client.responses.create.return_value = make_response("Edited summary")

        await apply_revisions_to_summary(
            summary=summary,
            revision_list=revision_list,
            client=mock_client,
            semaphore=mock_semaphore,
            tracker=mock_tracker,
            tracker_lock=mock_lock,
        )

        kwargs = mock_client.responses.create.call_args.kwargs
        assert kwargs["store"] is False
        assert "text" not in kwargs

        user_text = " ".join(
            part.get("text", "")
            for item in kwargs["input"]
            if item.get("role") == "user"
            for part in item.get("content", [])
        )
        assert "<text>" in user_text
        assert "Original summary text." in user_text
        assert "<revisions>" in user_text
        assert "Revised claim" in user_text


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
