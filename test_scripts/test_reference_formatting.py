#!/usr/bin/env python3
"""Deterministic tests for APA reference locator formatting."""

import os
import sys
import unittest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from geneknow.api.europepmc import format_apa_from_europepmc


BASE_METADATA = {
    "authorString": "Xu L, Wu J",
    "pubYear": "2022",
    "title": "Dok5 regulates proliferation and differentiation of osteoblast",
    "journalTitle": "J Musculoskelet Neuronal Interact",
    "journalVolume": "22",
    "issue": "1",
    "pageInfo": "113-122",
    "pmid": "35234166",
}


def metadata(**overrides):
    result = dict(BASE_METADATA)
    result.update(overrides)
    return [result]


class ReferenceLocatorFormattingTest(unittest.TestCase):
    def test_doi_is_preferred_over_pmid(self):
        citation = format_apa_from_europepmc(
            metadata(doi="10.1083/jcb.200401138")
        )
        self.assertTrue(
            citation.endswith("https://doi.org/10.1083/jcb.200401138"),
            citation,
        )
        self.assertNotIn("pubmed.ncbi.nlm.nih.gov", citation)

    def test_pmid_is_used_when_doi_is_absent(self):
        citation = format_apa_from_europepmc(metadata())
        self.assertTrue(
            citation.endswith("https://pubmed.ncbi.nlm.nih.gov/35234166/"),
            citation,
        )
        self.assertNotIn("doi.org", citation)

    def test_no_locator_when_doi_and_pmid_are_absent(self):
        citation = format_apa_from_europepmc(metadata(pmid=""))
        self.assertNotIn("http", citation)
        self.assertTrue(citation.endswith("113-122."), citation)

    def test_empty_pages_do_not_crash(self):
        citation = format_apa_from_europepmc(metadata(pageInfo=""))
        self.assertIn("https://pubmed.ncbi.nlm.nih.gov/35234166/", citation)


if __name__ == "__main__":
    unittest.main()
