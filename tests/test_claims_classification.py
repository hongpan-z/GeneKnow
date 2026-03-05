"""
Unit tests for the classify_claims function in llm/prompts.py

This is a pure function that doesn't require any external dependencies,
making it straightforward to test.
"""
import pytest

from GeneKnow.llm.prompts import classify_claims


class TestClassifyClaims:
    """Test cases for the classify_claims function."""

    @pytest.fixture
    def sample_claims(self):
        """Create sample claims for testing."""
        return [
            {"id": 1, "claim": "Gene A regulates cell type B"},
            {"id": 2, "claim": "Gene A is expressed in tissue X"},
            {"id": 3, "claim": "Gene A promotes differentiation"}
        ]

    def test_all_claims_supported_no_modifications(self, sample_claims):
        """Test when all claims are supported without modifications."""
        # All claims supported, no comments
        veri_report_list = [
            [
                {"id": 1, "support": "yes", "new": "", "cmt": ""},
                {"id": 2, "support": "yes", "new": "", "cmt": ""},
                {"id": 3, "support": "yes", "new": "", "cmt": ""}
            ],
            [
                {"id": 1, "support": "yes", "new": "", "cmt": ""},
                {"id": 2, "support": "yes", "new": "", "cmt": ""},
                {"id": 3, "support": "yes", "new": "", "cmt": ""}
            ]
        ]

        delete_cids, modify_cids, keep_cids = classify_claims(sample_claims, veri_report_list)

        assert len(delete_cids) == 0
        assert len(modify_cids) == 0
        assert len(keep_cids) == 3
        assert keep_cids == [1, 2, 3]

    def test_all_claims_unsupported(self, sample_claims):
        """Test when all claims are unsupported across all passages."""
        veri_report_list = [
            [
                {"id": 1, "support": "no", "new": "", "cmt": ""},
                {"id": 2, "support": "no", "new": "", "cmt": ""},
                {"id": 3, "support": "no", "new": "", "cmt": ""}
            ],
            [
                {"id": 1, "support": "no", "new": "", "cmt": ""},
                {"id": 2, "support": "no", "new": "", "cmt": ""},
                {"id": 3, "support": "no", "new": "", "cmt": ""}
            ]
        ]

        delete_cids, modify_cids, keep_cids = classify_claims(sample_claims, veri_report_list)

        assert len(delete_cids) == 3
        assert len(modify_cids) == 0
        assert len(keep_cids) == 0
        assert delete_cids == [1, 2, 3]

    def test_mixed_support_across_passages(self, sample_claims):
        """Test when claims have mixed support across different passages."""
        # Claim 1: supported in both -> keep
        # Claim 2: supported in one, unsupported in other -> keep (not all 'no')
        # Claim 3: unsupported in both -> delete
        veri_report_list = [
            [
                {"id": 1, "support": "yes", "new": "", "cmt": ""},
                {"id": 2, "support": "yes", "new": "", "cmt": ""},
                {"id": 3, "support": "no", "new": "", "cmt": ""}
            ],
            [
                {"id": 1, "support": "yes", "new": "", "cmt": ""},
                {"id": 2, "support": "no", "new": "", "cmt": ""},
                {"id": 3, "support": "no", "new": "", "cmt": ""}
            ]
        ]

        delete_cids, modify_cids, keep_cids = classify_claims(sample_claims, veri_report_list)

        assert len(delete_cids) == 1
        assert delete_cids == [3]
        assert len(keep_cids) == 2
        assert 1 in keep_cids and 2 in keep_cids
        assert len(modify_cids) == 0

    def test_claims_need_modification(self, sample_claims):
        """Test when claims need modification (have comments)."""
        veri_report_list = [
            [
                {"id": 1, "support": "yes", "new": "Gene A regulates cell type B during development", 
                 "cmt": "Add developmental context"},
                {"id": 2, "support": "yes", "new": "", "cmt": ""},
                {"id": 3, "support": "yes", "new": "", "cmt": ""}
            ],
            [
                {"id": 1, "support": "yes", "new": "", "cmt": ""},  # No comment here
                {"id": 2, "support": "yes", "new": "", "cmt": ""},
                {"id": 3, "support": "yes", "new": "", "cmt": ""}
            ]
        ]

        delete_cids, modify_cids, keep_cids = classify_claims(sample_claims, veri_report_list)

        # Claim 1 has a comment in at least one report -> modify
        assert len(modify_cids) == 1
        assert modify_cids == [1]
        assert len(delete_cids) == 0
        assert len(keep_cids) == 2

    def test_modification_takes_precedence_over_deletion(self, sample_claims):
        """Test that modify takes precedence over delete when both conditions apply."""
        # Claim 1: unsupported in all but has comment in one -> should be modify (not delete)
        veri_report_list = [
            [
                {"id": 1, "support": "no", "new": "Modified claim 1", "cmt": "Needs modification"},
                {"id": 2, "support": "yes", "new": "", "cmt": ""},
                {"id": 3, "support": "no", "new": "", "cmt": ""}
            ],
            [
                {"id": 1, "support": "no", "new": "", "cmt": ""},
                {"id": 2, "support": "yes", "new": "", "cmt": ""},
                {"id": 3, "support": "no", "new": "", "cmt": ""}
            ]
        ]

        delete_cids, modify_cids, keep_cids = classify_claims(sample_claims, veri_report_list)

        # Claim 1: unsupported everywhere BUT has a comment -> modify
        assert 1 in modify_cids
        # Claim 3: unsupported everywhere and no comment -> delete
        assert 3 in delete_cids
        # Claim 2: supported -> keep
        assert 2 in keep_cids

    def test_single_passage_report(self, sample_claims):
        """Test classification with only one verification report (one passage)."""
        veri_report_list = [
            [
                {"id": 1, "support": "yes", "new": "", "cmt": ""},
                {"id": 2, "support": "no", "new": "", "cmt": ""},
                {"id": 3, "support": "yes", "new": "Modified claim", "cmt": "Needs context"}
            ]
        ]

        delete_cids, modify_cids, keep_cids = classify_claims(sample_claims, veri_report_list)

        assert delete_cids == [2]
        assert modify_cids == [3]
        assert keep_cids == [1]

    def test_multiple_passages_modification_consensus(self, sample_claims):
        """Test when multiple passages suggest modifications for the same claim."""
        veri_report_list = [
            [
                {"id": 1, "support": "yes", "new": "Modified 1a", "cmt": "Context A"},
                {"id": 2, "support": "yes", "new": "", "cmt": ""},
                {"id": 3, "support": "yes", "new": "", "cmt": ""}
            ],
            [
                {"id": 1, "support": "yes", "new": "Modified 1b", "cmt": "Context B"},
                {"id": 2, "support": "yes", "new": "", "cmt": ""},
                {"id": 3, "support": "yes", "new": "", "cmt": ""}
            ],
            [
                {"id": 1, "support": "yes", "new": "", "cmt": ""},  # No modification
                {"id": 2, "support": "yes", "new": "", "cmt": ""},
                {"id": 3, "support": "yes", "new": "", "cmt": ""}
            ]
        ]

        delete_cids, modify_cids, keep_cids = classify_claims(sample_claims, veri_report_list)

        # Claim 1 has comments in some reports -> modify
        assert 1 in modify_cids
        assert len(modify_cids) == 1

    def test_empty_claims(self):
        """Test classification with empty claims list."""
        claims = []
        veri_report_list = []

        delete_cids, modify_cids, keep_cids = classify_claims(claims, veri_report_list)

        assert delete_cids == []
        assert modify_cids == []
        assert keep_cids == []

    def test_complex_scenario(self, sample_claims):
        """Test a complex scenario with all three categories."""
        veri_report_list = [
            [
                {"id": 1, "support": "yes", "new": "", "cmt": ""},  # Fully supported
                {"id": 2, "support": "yes", "new": "Modified 2", "cmt": "Needs tissue info"},  # Needs mod
                {"id": 3, "support": "no", "new": "", "cmt": ""}   # Not supported
            ],
            [
                {"id": 1, "support": "yes", "new": "", "cmt": ""},  # Fully supported
                {"id": 2, "support": "no", "new": "", "cmt": ""},   # Not supported (but has mod in other)
                {"id": 3, "support": "no", "new": "", "cmt": ""}   # Not supported
            ]
        ]

        delete_cids, modify_cids, keep_cids = classify_claims(sample_claims, veri_report_list)

        # Claim 1: supported everywhere, no comments -> keep
        assert 1 in keep_cids
        # Claim 2: has a comment in first report -> modify (takes precedence)
        assert 2 in modify_cids
        # Claim 3: unsupported everywhere, no comments -> delete
        assert 3 in delete_cids

        assert len(keep_cids) == 1
        assert len(modify_cids) == 1
        assert len(delete_cids) == 1


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
