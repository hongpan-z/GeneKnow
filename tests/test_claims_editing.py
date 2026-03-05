"""
Unit tests for the remove_unsupported_claims and modify_claims functions
"""
import pytest
import json
import asyncio
from unittest.mock import AsyncMock, MagicMock, patch

from GeneKnow.llm.prompts import remove_unsupported_claims, modify_claims


class TestRemoveUnsupportedClaims:
    """Test cases for remove_unsupported_claims function."""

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
            {"id": 2, "claim": "Gene A is expressed in tissue X"},
            {"id": 3, "claim": "Gene A promotes differentiation"}
        ]

    @pytest.mark.asyncio
    async def test_no_deletions_returns_original(self, mock_client, mock_semaphore, mock_tracker, mock_lock, sample_claims):
        """Test that original summary is returned when no claims need deletion."""
        summary = "Gene A regulates cell type B and is expressed in tissue X."
        delete_cids = []

        result = await remove_unsupported_claims(
            summary=summary,
            claims=sample_claims,
            delete_cids=delete_cids,
            client=mock_client,
            semaphore=mock_semaphore,
            tracker=mock_tracker,
            tracker_lock=mock_lock
        )

        assert result == summary
        mock_client.responses.create.assert_not_called()

    @pytest.mark.asyncio
    async def test_remove_single_claim(self, mock_client, mock_semaphore, mock_tracker, mock_lock, sample_claims):
        """Test removal of a single unsupported claim."""
        summary = "Gene A regulates cell type B and is expressed in tissue X."
        delete_cids = [2]

        mock_response = MagicMock()
        mock_response.output_text = "Gene A regulates cell type B."
        mock_response.usage = {"prompt_tokens": 50, "completion_tokens": 15}
        mock_client.responses.create.return_value = mock_response

        result = await remove_unsupported_claims(
            summary=summary,
            claims=sample_claims,
            delete_cids=delete_cids,
            client=mock_client,
            semaphore=mock_semaphore,
            tracker=mock_tracker,
            tracker_lock=mock_lock
        )

        assert result == "Gene A regulates cell type B."
        mock_client.responses.create.assert_called_once()
        mock_tracker.update.assert_called_once()

    @pytest.mark.asyncio
    async def test_remove_multiple_claims(self, mock_client, mock_semaphore, mock_tracker, mock_lock, sample_claims):
        """Test removal of multiple unsupported claims."""
        summary = "Gene A regulates cell type B, is expressed in tissue X, and promotes differentiation."
        delete_cids = [2, 3]

        mock_response = MagicMock()
        mock_response.output_text = "Gene A regulates cell type B."
        mock_response.usage = {"prompt_tokens": 50, "completion_tokens": 15}
        mock_client.responses.create.return_value = mock_response

        result = await remove_unsupported_claims(
            summary=summary,
            claims=sample_claims,
            delete_cids=delete_cids,
            client=mock_client,
            semaphore=mock_semaphore,
            tracker=mock_tracker,
            tracker_lock=mock_lock
        )

        assert result == "Gene A regulates cell type B."

    @pytest.mark.asyncio
    async def test_remove_all_claims(self, mock_client, mock_semaphore, mock_tracker, mock_lock, sample_claims):
        """Test removal when all claims are unsupported (handled by caller)."""
        # Note: The actual "all claims deleted" case is handled by verify_article_summary
        # This function would still try to process it
        summary = "Gene A regulates cell type B, is expressed in tissue X, and promotes differentiation."
        delete_cids = [1, 2, 3]

        mock_response = MagicMock()
        mock_response.output_text = ""
        mock_response.usage = {"prompt_tokens": 50, "completion_tokens": 5}
        mock_client.responses.create.return_value = mock_response

        result = await remove_unsupported_claims(
            summary=summary,
            claims=sample_claims,
            delete_cids=delete_cids,
            client=mock_client,
            semaphore=mock_semaphore,
            tracker=mock_tracker,
            tracker_lock=mock_lock
        )

        assert result == ""

    @pytest.mark.asyncio
    async def test_api_call_includes_correct_claims(self, mock_client, mock_semaphore, mock_tracker, mock_lock, sample_claims):
        """Test that API call includes the correct claims to delete."""
        summary = "Some summary text."
        delete_cids = [1, 3]

        mock_response = MagicMock()
        mock_response.output_text = "Edited summary"
        mock_response.usage = {"prompt_tokens": 50, "completion_tokens": 15}
        mock_client.responses.create.return_value = mock_response

        await remove_unsupported_claims(
            summary=summary,
            claims=sample_claims,
            delete_cids=delete_cids,
            client=mock_client,
            semaphore=mock_semaphore,
            tracker=mock_tracker,
            tracker_lock=mock_lock
        )

        # Check that the API was called with the correct claims
        call_args = mock_client.responses.create.call_args
        input_data = call_args[1]["input"]
        
        # Find the user content with claims
        user_content = None
        for item in input_data:
            if item.get("role") == "user":
                for content_item in item.get("content", []):
                    if "<claims>" in content_item.get("text", ""):
                        user_content = content_item["text"]
                        break
        
        assert user_content is not None
        assert "Gene A regulates cell type B" in user_content
        assert "Gene A promotes differentiation" in user_content
        assert "Gene A is expressed in tissue X" not in user_content  # Not in delete_cids


class TestModifyClaims:
    """Test cases for modify_claims function."""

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
            {"id": 2, "claim": "Gene A is expressed in tissue X"},
            {"id": 3, "claim": "Gene A promotes differentiation"}
        ]

    @pytest.fixture
    def sample_veri_reports(self):
        """Create sample verification reports."""
        return [
            [
                {"id": 1, "support": "yes", "new": "Gene A regulates cell type B during development", "cmt": "Add context"},
                {"id": 2, "support": "yes", "new": "", "cmt": ""},
                {"id": 3, "support": "yes", "new": "", "cmt": ""}
            ],
            [
                {"id": 1, "support": "yes", "new": "", "cmt": ""},  # No modification in second report
                {"id": 2, "support": "yes", "new": "", "cmt": ""},
                {"id": 3, "support": "yes", "new": "", "cmt": ""}
            ]
        ]

    @pytest.mark.asyncio
    async def test_no_modifications_returns_original(self, mock_client, mock_semaphore, mock_tracker, mock_lock, 
                                                      sample_claims, sample_veri_reports):
        """Test that original summary is returned when no claims need modification."""
        summary = "Gene A regulates cell type B."
        modify_cids = []

        result = await modify_claims(
            summary=summary,
            claims=sample_claims,
            modify_cids=modify_cids,
            veri_report_list=sample_veri_reports,
            client=mock_client,
            semaphore=mock_semaphore,
            tracker=mock_tracker,
            tracker_lock=mock_lock
        )

        assert result == summary
        mock_client.responses.create.assert_not_called()

    @pytest.mark.asyncio
    async def test_modify_single_claim(self, mock_client, mock_semaphore, mock_tracker, mock_lock,
                                       sample_claims, sample_veri_reports):
        """Test modification of a single claim."""
        summary = "Gene A regulates cell type B and is expressed in tissue X."
        modify_cids = [1]

        mock_response = MagicMock()
        mock_response.output_text = "Gene A regulates cell type B during development and is expressed in tissue X."
        mock_response.usage = {"prompt_tokens": 50, "completion_tokens": 20}
        mock_client.responses.create.return_value = mock_response

        result = await modify_claims(
            summary=summary,
            claims=sample_claims,
            modify_cids=modify_cids,
            veri_report_list=sample_veri_reports,
            client=mock_client,
            semaphore=mock_semaphore,
            tracker=mock_tracker,
            tracker_lock=mock_lock
        )

        assert result == "Gene A regulates cell type B during development and is expressed in tissue X."
        mock_client.responses.create.assert_called_once()

    @pytest.mark.asyncio
    async def test_modify_multiple_claims(self, mock_client, mock_semaphore, mock_tracker, mock_lock, sample_claims):
        """Test modification of multiple claims."""
        summary = "Gene A regulates cell type B and promotes differentiation."
        modify_cids = [1, 3]

        # Verification reports with modifications for both claims
        veri_reports = [
            [
                {"id": 1, "support": "yes", "new": "Gene A regulates cell type B during development", "cmt": ""},
                {"id": 2, "support": "yes", "new": "", "cmt": ""},
                {"id": 3, "support": "yes", "new": "Gene A promotes differentiation in neural tissue", "cmt": ""}
            ]
        ]

        mock_response = MagicMock()
        mock_response.output_text = "Gene A regulates cell type B during development and promotes differentiation in neural tissue."
        mock_response.usage = {"prompt_tokens": 50, "completion_tokens": 25}
        mock_client.responses.create.return_value = mock_response

        result = await modify_claims(
            summary=summary,
            claims=sample_claims,
            modify_cids=modify_cids,
            veri_report_list=veri_reports,
            client=mock_client,
            semaphore=mock_semaphore,
            tracker=mock_tracker,
            tracker_lock=mock_lock
        )

        assert "during development" in result
        assert "neural tissue" in result

    @pytest.mark.asyncio
    async def test_concatenate_modifications_from_multiple_reports(self, mock_client, mock_semaphore, mock_tracker, mock_lock, sample_claims):
        """Test that modifications from multiple reports are concatenated."""
        summary = "Gene A regulates cell type B."
        modify_cids = [1]

        # Different modifications from different passages
        veri_reports = [
            [
                {"id": 1, "support": "yes", "new": "Gene A regulates cell type B during development", "cmt": ""},
                {"id": 2, "support": "yes", "new": "", "cmt": ""},
                {"id": 3, "support": "yes", "new": "", "cmt": ""}
            ],
            [
                {"id": 1, "support": "yes", "new": "Gene A regulates cell type B in neural tissue", "cmt": ""},
                {"id": 2, "support": "yes", "new": "", "cmt": ""},
                {"id": 3, "support": "yes", "new": "", "cmt": ""}
            ]
        ]

        mock_response = MagicMock()
        mock_response.output_text = "Gene A regulates cell type B during development and in neural tissue."
        mock_response.usage = {"prompt_tokens": 50, "completion_tokens": 20}
        mock_client.responses.create.return_value = mock_response

        await modify_claims(
            summary=summary,
            claims=sample_claims,
            modify_cids=modify_cids,
            veri_report_list=veri_reports,
            client=mock_client,
            semaphore=mock_semaphore,
            tracker=mock_tracker,
            tracker_lock=mock_lock
        )

        # Check that the API call includes both modifications
        call_args = mock_client.responses.create.call_args
        input_data = call_args[1]["input"]
        
        user_content = None
        for item in input_data:
            if item.get("role") == "user":
                for content_item in item.get("content", []):
                    if "<JSON>" in content_item.get("text", ""):
                        user_content = content_item["text"]
                        break
        
        assert user_content is not None
        assert "during development" in user_content
        assert "neural tissue" in user_content

    @pytest.mark.asyncio
    async def test_empty_new_claims_filtered(self, mock_client, mock_semaphore, mock_tracker, mock_lock, sample_claims):
        """Test that empty new claims are filtered out when concatenating."""
        summary = "Gene A regulates cell type B."
        modify_cids = [1]

        # Only one report has a modification
        veri_reports = [
            [
                {"id": 1, "support": "yes", "new": "Gene A regulates cell type B during development", "cmt": ""},
                {"id": 2, "support": "yes", "new": "", "cmt": ""},
                {"id": 3, "support": "yes", "new": "", "cmt": ""}
            ],
            [
                {"id": 1, "support": "yes", "new": "", "cmt": ""},  # Empty modification
                {"id": 2, "support": "yes", "new": "", "cmt": ""},
                {"id": 3, "support": "yes", "new": "", "cmt": ""}
            ]
        ]

        mock_response = MagicMock()
        mock_response.output_text = "Gene A regulates cell type B during development."
        mock_response.usage = {"prompt_tokens": 50, "completion_tokens": 15}
        mock_client.responses.create.return_value = mock_response

        await modify_claims(
            summary=summary,
            claims=sample_claims,
            modify_cids=modify_cids,
            veri_report_list=veri_reports,
            client=mock_client,
            semaphore=mock_semaphore,
            tracker=mock_tracker,
            tracker_lock=mock_lock
        )

        # Verify API was called
        mock_client.responses.create.assert_called_once()


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
