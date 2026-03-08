"""
Integration tests for the verify_article_summary function in llm/prompts.py

These tests verify the end-to-end workflow of the verification process,
ensuring all the component functions work together correctly.
"""
import pytest
import json
import asyncio
import pandas as pd
from unittest.mock import AsyncMock, MagicMock, patch, call

from geneknow.llm.prompts import verify_article_summary


class TestVerifyArticleSummary:
    """Integration test cases for verify_article_summary function."""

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
    def prompt_parameters(self, mock_client):
        """Create sample prompt parameters."""
        return {
            "g_insert": "GeneA",
            "ct_insert": "CellTypeB",
            "client": mock_client
        }

    @pytest.fixture
    def sample_passages(self):
        """Create sample passages as a pandas Series."""
        return pd.Series([
            "GeneA regulates CellTypeB during development.",
            "GeneA is expressed in CellTypeB in adult tissue."
        ])

    def _create_mock_responses_all_supported(self):
        """Helper to create mock responses for all claims supported scenario."""
        # Response for claim extraction
        extract_response = MagicMock()
        extract_response.output_text = json.dumps([
            {"id": 1, "claim": "GeneA regulates CellTypeB"},
            {"id": 2, "claim": "GeneA is expressed in CellTypeB"}
        ])
        extract_response.usage = {"prompt_tokens": 100, "completion_tokens": 30}
        
        # Responses for verification against each passage
        verify_response1 = MagicMock()
        verify_response1.output_text = json.dumps([
            {"id": 1, "support": "yes", "new": "", "cmt": ""},
            {"id": 2, "support": "yes", "new": "", "cmt": ""}
        ])
        verify_response1.usage = {"prompt_tokens": 80, "completion_tokens": 20}
        
        verify_response2 = MagicMock()
        verify_response2.output_text = json.dumps([
            {"id": 1, "support": "yes", "new": "", "cmt": ""},
            {"id": 2, "support": "yes", "new": "", "cmt": ""}
        ])
        verify_response2.usage = {"prompt_tokens": 80, "completion_tokens": 20}
        
        return [extract_response, verify_response1, verify_response2]

    def _create_mock_responses_with_deletions(self):
        """Helper to create mock responses for claims needing deletion scenario."""
        # Response for claim extraction
        extract_response = MagicMock()
        extract_response.output_text = json.dumps([
            {"id": 1, "claim": "GeneA regulates CellTypeB"},
            {"id": 2, "claim": "GeneA causes disease X"}  # This will be unsupported
        ])
        extract_response.usage = {"prompt_tokens": 100, "completion_tokens": 30}
        
        # Responses for verification
        verify_response1 = MagicMock()
        verify_response1.output_text = json.dumps([
            {"id": 1, "support": "yes", "new": "", "cmt": ""},
            {"id": 2, "support": "no", "new": "", "cmt": ""}  # Unsupported
        ])
        verify_response1.usage = {"prompt_tokens": 80, "completion_tokens": 20}
        
        verify_response2 = MagicMock()
        verify_response2.output_text = json.dumps([
            {"id": 1, "support": "yes", "new": "", "cmt": ""},
            {"id": 2, "support": "no", "new": "", "cmt": ""}  # Unsupported
        ])
        verify_response2.usage = {"prompt_tokens": 80, "completion_tokens": 20}
        
        # Response for removing unsupported claims
        remove_response = MagicMock()
        remove_response.output_text = "GeneA regulates CellTypeB."
        remove_response.usage = {"prompt_tokens": 60, "completion_tokens": 15}
        
        return [extract_response, verify_response1, verify_response2, remove_response]

    def _create_mock_responses_with_modifications(self):
        """Helper to create mock responses for claims needing modification scenario."""
        # Response for claim extraction
        extract_response = MagicMock()
        extract_response.output_text = json.dumps([
            {"id": 1, "claim": "GeneA regulates CellTypeB"},
            {"id": 2, "claim": "GeneA is expressed in CellTypeB"}
        ])
        extract_response.usage = {"prompt_tokens": 100, "completion_tokens": 30}
        
        # Responses for verification with modifications needed
        verify_response1 = MagicMock()
        verify_response1.output_text = json.dumps([
            {"id": 1, "support": "yes", "new": "GeneA regulates CellTypeB during development", 
             "cmt": "Add developmental context"},
            {"id": 2, "support": "yes", "new": "", "cmt": ""}
        ])
        verify_response1.usage = {"prompt_tokens": 80, "completion_tokens": 25}
        
        verify_response2 = MagicMock()
        verify_response2.output_text = json.dumps([
            {"id": 1, "support": "yes", "new": "", "cmt": ""},  # No modification in second passage
            {"id": 2, "support": "yes", "new": "", "cmt": ""}
        ])
        verify_response2.usage = {"prompt_tokens": 80, "completion_tokens": 20}
        
        # Response for modifying claims
        modify_response = MagicMock()
        modify_response.output_text = "GeneA regulates CellTypeB during development and is expressed in CellTypeB."
        modify_response.usage = {"prompt_tokens": 70, "completion_tokens": 20}
        
        return [extract_response, verify_response1, verify_response2, modify_response]

    def _create_mock_responses_all_unsupported(self):
        """Helper to create mock responses for all claims unsupported scenario."""
        # Response for claim extraction
        extract_response = MagicMock()
        extract_response.output_text = json.dumps([
            {"id": 1, "claim": "GeneA regulates CellTypeB"},
            {"id": 2, "claim": "GeneA causes disease X"}
        ])
        extract_response.usage = {"prompt_tokens": 100, "completion_tokens": 30}
        
        # Responses for verification - all unsupported
        verify_response1 = MagicMock()
        verify_response1.output_text = json.dumps([
            {"id": 1, "support": "no", "new": "", "cmt": ""},
            {"id": 2, "support": "no", "new": "", "cmt": ""}
        ])
        verify_response1.usage = {"prompt_tokens": 80, "completion_tokens": 20}
        
        verify_response2 = MagicMock()
        verify_response2.output_text = json.dumps([
            {"id": 1, "support": "no", "new": "", "cmt": ""},
            {"id": 2, "support": "no", "new": "", "cmt": ""}
        ])
        verify_response2.usage = {"prompt_tokens": 80, "completion_tokens": 20}
        
        return [extract_response, verify_response1, verify_response2]

    @pytest.mark.asyncio
    async def test_verify_all_claims_supported(self, mock_client, mock_semaphore, mock_tracker, mock_lock,
                                               prompt_parameters, sample_passages):
        """Test verification when all claims are supported without modifications."""
        mock_responses = self._create_mock_responses_all_supported()
        mock_client.responses.create.side_effect = mock_responses

        summary = "GeneA regulates CellTypeB and is expressed in CellTypeB."
        
        result = await verify_article_summary(
            target_summary=summary,
            passages=sample_passages,
            tracker=mock_tracker,
            prompt_paramters=prompt_parameters,
            tracker_lock=mock_lock,
            semaphore=mock_semaphore
        )

        # Should return original summary since no edits needed
        assert result == summary
        assert mock_client.responses.create.call_count == 3  # 1 extract + 2 verify

    @pytest.mark.asyncio
    async def test_verify_with_claim_deletions(self, mock_client, mock_semaphore, mock_tracker, mock_lock,
                                               prompt_parameters, sample_passages):
        """Test verification with unsupported claims being removed."""
        mock_responses = self._create_mock_responses_with_deletions()
        mock_client.responses.create.side_effect = mock_responses

        summary = "GeneA regulates CellTypeB and causes disease X."
        
        result = await verify_article_summary(
            target_summary=summary,
            passages=sample_passages,
            tracker=mock_tracker,
            prompt_paramters=prompt_parameters,
            tracker_lock=mock_lock,
            semaphore=mock_semaphore
        )

        # Should return summary with unsupported claim removed
        assert result == "GeneA regulates CellTypeB."
        assert mock_client.responses.create.call_count == 4  # 1 extract + 2 verify + 1 remove

    @pytest.mark.asyncio
    async def test_verify_with_claim_modifications(self, mock_client, mock_semaphore, mock_tracker, mock_lock,
                                                   prompt_parameters, sample_passages):
        """Test verification with claims needing modification."""
        mock_responses = self._create_mock_responses_with_modifications()
        mock_client.responses.create.side_effect = mock_responses

        summary = "GeneA regulates CellTypeB and is expressed in CellTypeB."
        
        result = await verify_article_summary(
            target_summary=summary,
            passages=sample_passages,
            tracker=mock_tracker,
            prompt_paramters=prompt_parameters,
            tracker_lock=mock_lock,
            semaphore=mock_semaphore
        )

        # Should return summary with modified claim
        assert "during development" in result
        assert mock_client.responses.create.call_count == 4  # 1 extract + 2 verify + 1 modify

    @pytest.mark.asyncio
    async def test_verify_all_claims_unsupported(self, mock_client, mock_semaphore, mock_tracker, mock_lock,
                                                 prompt_parameters, sample_passages):
        """Test verification when all claims are unsupported."""
        mock_responses = self._create_mock_responses_all_unsupported()
        mock_client.responses.create.side_effect = mock_responses

        summary = "GeneA regulates CellTypeB and causes disease X."
        
        result = await verify_article_summary(
            target_summary=summary,
            passages=sample_passages,
            tracker=mock_tracker,
            prompt_paramters=prompt_parameters,
            tracker_lock=mock_lock,
            semaphore=mock_semaphore
        )

        # Should return "no function revealed" when all claims are unsupported
        assert result == "no function revealed"
        assert mock_client.responses.create.call_count == 3  # 1 extract + 2 verify (no editing calls)

    @pytest.mark.asyncio
    async def test_verify_extraction_failure(self, mock_client, mock_semaphore, mock_tracker, mock_lock,
                                            prompt_parameters, sample_passages):
        """Test handling when claim extraction fails completely."""
        # Return invalid responses that fail validation
        bad_response = MagicMock()
        bad_response.output_text = json.dumps([
            {"id": "invalid", "claim": "Invalid claim"}
        ])
        bad_response.usage = {"prompt_tokens": 50, "completion_tokens": 20}
        
        mock_client.responses.create.return_value = bad_response

        summary = "GeneA regulates CellTypeB."
        
        result = await verify_article_summary(
            target_summary=summary,
            passages=sample_passages,
            tracker=mock_tracker,
            prompt_paramters=prompt_parameters,
            tracker_lock=mock_lock,
            semaphore=mock_semaphore
        )

        # Should return original summary when extraction fails
        assert result == summary

    @pytest.mark.asyncio
    async def test_verify_verification_failure(self, mock_client, mock_semaphore, mock_tracker, mock_lock,
                                              prompt_parameters, sample_passages):
        """Test handling when verification fails."""
        # Valid extraction response
        extract_response = MagicMock()
        extract_response.output_text = json.dumps([
            {"id": 1, "claim": "GeneA regulates CellTypeB"}
        ])
        extract_response.usage = {"prompt_tokens": 100, "completion_tokens": 15}
        
        # Invalid verification response (fails validation)
        bad_verify_response = MagicMock()
        bad_verify_response.output_text = json.dumps([
            {"id": 1, "support": "invalid", "new": "", "cmt": ""}
        ])
        bad_verify_response.usage = {"prompt_tokens": 50, "completion_tokens": 15}
        
        mock_client.responses.create.side_effect = [
            extract_response, bad_verify_response, bad_verify_response  # 2 attempts
        ]

        summary = "GeneA regulates CellTypeB."
        
        result = await verify_article_summary(
            target_summary=summary,
            passages=sample_passages,
            tracker=mock_tracker,
            prompt_paramters=prompt_parameters,
            tracker_lock=mock_lock,
            semaphore=mock_semaphore
        )

        # Should return "Verification Failed" when verification fails
        assert result == "Verification Failed"

    @pytest.mark.asyncio
    async def test_verify_empty_passages(self, mock_client, mock_semaphore, mock_tracker, mock_lock,
                                        prompt_parameters):
        """Test verification with empty passages."""
        # Valid extraction response
        extract_response = MagicMock()
        extract_response.output_text = json.dumps([
            {"id": 1, "claim": "GeneA regulates CellTypeB"}
        ])
        extract_response.usage = {"prompt_tokens": 100, "completion_tokens": 15}
        
        mock_client.responses.create.return_value = extract_response

        empty_passages = pd.Series([])
        summary = "GeneA regulates CellTypeB."
        
        result = await verify_article_summary(
            target_summary=summary,
            passages=empty_passages,
            tracker=mock_tracker,
            prompt_paramters=prompt_parameters,
            tracker_lock=mock_lock,
            semaphore=mock_semaphore
        )

        # Should handle empty passages gracefully
        assert result == "Verification Failed"

    @pytest.mark.asyncio
    async def test_verify_usage_tracking(self, mock_client, mock_semaphore, mock_tracker, mock_lock,
                                        prompt_parameters, sample_passages):
        """Test that usage tracking is called for each API call."""
        mock_responses = self._create_mock_responses_all_supported()
        mock_client.responses.create.side_effect = mock_responses

        summary = "GeneA regulates CellTypeB and is expressed in CellTypeB."
        
        await verify_article_summary(
            target_summary=summary,
            passages=sample_passages,
            tracker=mock_tracker,
            prompt_paramters=prompt_parameters,
            tracker_lock=mock_lock,
            semaphore=mock_semaphore
        )

        # Should track usage for each API call
        assert mock_tracker.update.call_count == 3  # 1 extract + 2 verify


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
