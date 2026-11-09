"""
Unit tests for classify_claims and generate_revision_list in llm/prompts.py.
"""
import pytest

from geneknow.llm.prompts import classify_claims, generate_revision_list


def report(*flags):
    return [
        {"id": i, "flag": flag, "new": ""}
        for i, flag in enumerate(flags, start=1)
    ]


class TestClassifyClaims:
    """Test cases for classify_claims."""

    @pytest.fixture
    def sample_claims(self):
        return [
            {"id": 1, "claim": "Gene A regulates cell type B"},
            {"id": 2, "claim": "Gene A is expressed in tissue X"},
            {"id": 3, "claim": "Gene A promotes differentiation"},
        ]

    def test_all_claims_supported(self, sample_claims):
        veri_report_list = [
            report("yes", "yes", "yes"),
            report("yes", "yes", "yes"),
        ]

        result = classify_claims(sample_claims, veri_report_list)

        assert result == {"delete_cids": [], "revise_cids": [], "keep_cids": [1, 2, 3]}

    def test_all_claims_unsupported(self, sample_claims):
        veri_report_list = [
            report("no", "no", "no"),
            report("no", "no", "no"),
        ]

        result = classify_claims(sample_claims, veri_report_list)

        assert result == {"delete_cids": [1, 2, 3], "revise_cids": [], "keep_cids": []}

    def test_mixed_support_across_passages(self, sample_claims):
        veri_report_list = [
            report("yes", "yes", "no"),
            report("yes", "no", "no"),
        ]

        result = classify_claims(sample_claims, veri_report_list)

        assert result["keep_cids"] == [1, 2]
        assert result["delete_cids"] == [3]
        assert result["revise_cids"] == []

    def test_partial_claims_are_revised(self, sample_claims):
        veri_report_list = [
            report("yes", "partial", "no"),
            report("yes", "partial", "no"),
        ]

        result = classify_claims(sample_claims, veri_report_list)

        assert result["keep_cids"] == [1]
        assert result["revise_cids"] == [2]
        assert result["delete_cids"] == [3]

    def test_any_yes_takes_precedence_over_partial(self, sample_claims):
        veri_report_list = [
            report("yes", "partial", "partial"),
            report("partial", "partial", "partial"),
        ]

        result = classify_claims(sample_claims, veri_report_list)

        assert result["keep_cids"] == [1]
        assert result["revise_cids"] == [2, 3]

    def test_partial_with_no_yes_is_revised(self, sample_claims):
        veri_report_list = [
            report("partial", "no", "no"),
            report("no", "no", "no"),
        ]

        result = classify_claims(sample_claims, veri_report_list)

        assert result["revise_cids"] == [1]
        assert result["delete_cids"] == [2, 3]
        assert result["keep_cids"] == []

    def test_empty_claims(self):
        result = classify_claims([], [])

        assert result == {"delete_cids": [], "revise_cids": [], "keep_cids": []}


class TestGenerateRevisionList:
    """Test cases for generate_revision_list."""

    @pytest.fixture
    def sample_claims(self):
        return [
            {"id": 1, "claim": "Gene A regulates cell type B"},
            {"id": 2, "claim": "Gene A is expressed in tissue X"},
            {"id": 3, "claim": "Gene A promotes differentiation"},
        ]

    def test_deletes_and_revisions(self, sample_claims):
        veri_report_list = [
            [
                {"id": 1, "flag": "yes", "new": ""},
                {"id": 2, "flag": "partial", "new": "Gene A is expressed in tissue X during development"},
                {"id": 3, "flag": "no", "new": ""},
            ]
        ]
        classification = {"delete_cids": [3], "revise_cids": [2], "keep_cids": [1]}

        revision_list, final_claims = generate_revision_list(
            sample_claims, veri_report_list, classification
        )

        assert revision_list == [
            {"id": 3, "old": "Gene A promotes differentiation", "new": ""},
            {
                "id": 2,
                "old": "Gene A is expressed in tissue X",
                "new": "Gene A is expressed in tissue X during development",
            },
        ]
        assert final_claims == [
            {"id": 1, "claim": "Gene A regulates cell type B"},
            {"id": 2, "claim": "Gene A is expressed in tissue X during development"},
        ]

    def test_picks_most_similar_revision(self, sample_claims):
        veri_report_list = [
            [
                {"id": 1, "flag": "partial", "new": "Gene A regulates cell type B in the brain"},
                {"id": 2, "flag": "yes", "new": ""},
                {"id": 3, "flag": "yes", "new": ""},
            ],
            [
                {"id": 1, "flag": "partial", "new": "Gene A regulates cell type B during development"},
                {"id": 2, "flag": "yes", "new": ""},
                {"id": 3, "flag": "yes", "new": ""},
            ],
        ]
        classification = {"delete_cids": [], "revise_cids": [1], "keep_cids": [2, 3]}

        revision_list, final_claims = generate_revision_list(
            sample_claims, veri_report_list, classification
        )

        assert len(revision_list) == 1
        assert "during development" in revision_list[0]["new"]
        assert final_claims[0]["claim"] == revision_list[0]["new"]

    def test_no_revisions_returns_original_claims(self, sample_claims):
        classification = {"delete_cids": [], "revise_cids": [], "keep_cids": [1, 2, 3]}

        revision_list, final_claims = generate_revision_list(
            sample_claims, [], classification
        )

        assert revision_list == []
        assert final_claims == sample_claims


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
