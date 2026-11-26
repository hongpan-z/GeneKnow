# Local full-text template

GeneKnow reads `.txt` and `.md` files as plain text and splits passages on blank lines. Prerun may also populate this folder with API-downloaded `.xml` files. Name each file by its PMCID, for example:

```text
PMC1234567.md
PMC1234567.txt
```



## Optional metadata

PMCID: PMC1234567
PMID: 1234567
Title: Optional paper title

Metadata-only blocks are ignored during evidence extraction.



## Abstract

The abstract or summary of the paper



## Results

Write one evidence paragraph per block, separated by a blank line. Single line breaks inside a paragraph are joined automatically.



## Figure and table captions

Figure 1. Include caption text here when it describes a relevant gene/context
relationship.



Table 1. Include table captions here when they contain useful evidence.



## Discussion

Additional evidence paragraphs can follow. Headings, bullet markers, and simple
Markdown links are allowed. Images are not needed.
