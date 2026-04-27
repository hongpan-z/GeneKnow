import html
import pandas as pd
import re
from pathlib import Path

# GeneKnow HTML Report Generator
# Generates HTML reports from GeneKnow discover mode CSV output

# Allowed HTML tags in references (preserved during escaping)
ALLOWED_HTML_TAGS = {'sup', 'sub', 'i', 'em', 'b', 'strong', 'span'}


def _escape_html_except_allowed(text: str) -> str:
    """
    Escape HTML special characters while preserving allowed formatting tags.

    This function escapes HTML entities for security, but preserves allowed
    formatting tags like <sup>, <i>, <b>, etc. that may be in reference text.

    Args:
        text: Input text that may contain HTML tags

    Returns:
        Text with HTML escaped except for allowed tags
    """
    # Pattern to match HTML tags: <tag> or </tag> or <tag attr="...">
    tag_pattern = re.compile(r'<(/?)(\w+)([^>]*)>')

    result = []
    last_end = 0

    for match in tag_pattern.finditer(text):
        # Get the text before this tag and escape it
        before_tag = text[last_end:match.start()]
        result.append(html.escape(before_tag))

        # Check if this is an allowed tag
        tag_name = match.group(2).lower()
        if tag_name in ALLOWED_HTML_TAGS:
            # Preserve the allowed tag as-is
            result.append(match.group(0))
        else:
            # Escape the disallowed tag
            result.append(html.escape(match.group(0)))

        last_end = match.end()

    # Add any remaining text after the last tag
    if last_end < len(text):
        result.append(html.escape(text[last_end:]))

    return ''.join(result)


def _make_doi_link(ref: str) -> str:
    """Convert DOI URLs in reference to hyperlinks."""
    # Match https://doi.org/... URLs (non-greedy)
    pattern = r'(https://doi\.org/[^\s]+)'

    def replace(match):
        url = match.group(1)
        return f'<a href="{html.escape(url)}" target="_blank">{html.escape(url)}</a>'
    return re.sub(pattern, replace, ref)


def _make_details_link(gene: str, pmid: str) -> str:
    """Create details link for a reference."""
    if pmid == "N/A":
        return ""
    return f' <a href="html/{html.escape(gene)}_PMID{html.escape(pmid)}.html" target="_blank" class="details-link">Details →</a>'


def _normalize_references(references) -> list:
    """Normalize references to a list format.

    Handles both list and string formats, split string separated references to a list.
    """
    if references is None:
        return []
    if isinstance(references, list):
        return references
    # Handle string format (newline-separated)
    return [r.strip() for r in str(references).split("\n") if r.strip()]


def _gene_data_to_html_block(gene: str, summary: str, pmid_str: str,
                             references: list, note: str,
                             citations_map: dict = None) -> str:
    """Convert gene data to HTML block.

    Args:
        gene: Gene name
        summary: Gene summary text
        pmid_str: PMID string (newline-separated)
        references: List of reference strings
        note: Note text (optional)
        citations_map: Optional dict mapping PMID -> num_citations

    Returns:
        HTML block string for the gene
    """
    gene_escaped = html.escape(str(gene))
    summary_escaped = html.escape(str(summary))
    citations_map = citations_map or {}

    # Parse PMIDs (newline-separated)
    pmids = [p.strip() for p in str(pmid_str).split("\n") if p.strip()]

    # Convert references to HTML with hyperlinks (DOI, PMID, details)
    def process_reference(ref_text, idx):
        pmid = pmids[idx] if idx < len(pmids) else "N/A"
        # Escape HTML while preserving allowed formatting tags (<sup>, <i>, etc.)
        escaped_ref = _escape_html_except_allowed(ref_text)
        ref_with_doi = _make_doi_link(escaped_ref)
        details_link = _make_details_link(gene, pmid)

        # Build PMID hyperlink
        if pmid != "N/A":
            pmid_url = f"https://pubmed.ncbi.nlm.nih.gov/{html.escape(pmid)}/"
            pmid_link = f'<a href="{pmid_url}" target="_blank">{html.escape(pmid)}</a>'
        else:
            pmid_link = pmid

        # Build citation line
        num_citations = citations_map.get(pmid, "")
        if num_citations:
            citation_line = f'Cited by: <b>{html.escape(str(num_citations))}</b>  PMID: {pmid_link}  {details_link}'
        else:
            citation_line = f'PMID: {pmid_link}  {details_link}'

        return f"<li>{ref_with_doi}<br>{citation_line}</li>"

    refs_list_html = "\n".join(
        process_reference(r, i) for i, r in enumerate(references)
    )

    # Handle optional Note field
    note_html = ""
    if note and str(note).strip():
        note_escaped = html.escape(str(note))
        note_html = f'<div class="note-box"><strong>Note:</strong> {note_escaped}</div>'

    return f"""
        <section class="card">
          <div class="card-header">
            <h2 class="gene">{gene_escaped}</h2>
          </div>

          <p class="summary">{summary_escaped}</p>
          
          {note_html}

          <details class="refs">
            <summary>References</summary>
            <ul>
              {refs_list_html}
            </ul>
          </details>
        </section>
        """


def df_to_gene_blocks_html(df: pd.DataFrame, sort_by_gene: bool = True,
                           citations_map: dict = None) -> str:
    """Convert a dataframe with Gene/Summary/PMID/References/Note into HTML blocks with dropdown references.

    Args:
        df: DataFrame with Gene, Summary, PMID, References (or Reference), Note columns
        sort_by_gene: If True (default), sort gene blocks alphabetically by gene name (case-insensitive)
        citations_map: Optional dict mapping PMID -> num_citations

    Returns:
        Concatenated HTML blocks string
    """
    # Sort by gene name if requested (case-insensitive)
    if sort_by_gene:
        df = df.sort_values(by="Gene", key=lambda col: col.str.lower())

    blocks = []
    for _, row in df.iterrows():
        # Normalize references: handle both 'References' and 'Reference' columns
        refs_raw = row.get("References") if pd.notna(
            row.get("References")) else row.get("Reference", "")
        refs = _normalize_references(refs_raw)

        # Get PMID string
        pmid_str = str(row["PMID"]) if pd.notna(row.get("PMID")) else ""

        # Get note
        note = str(row["Note"]) if pd.notna(row.get("Note")) else ""

        block = _gene_data_to_html_block(
            gene=str(row["Gene"]),
            summary=str(row["Summary"]),
            pmid_str=pmid_str,
            references=refs,
            note=note,
            citations_map=citations_map
        )
        blocks.append(block)

    return "\n".join(blocks)


def report_dicts_to_gene_blocks_html(report_dicts: list, sort_by_gene: bool = True,
                                     citations_map: dict = None) -> str:
    """Convert a list of report dictionaries to HTML blocks.

    Args:
        report_dicts: List of dictionaries with keys: Gene, Summary, PMID, References (or Reference), Note
        sort_by_gene: If True (default), sort gene blocks alphabetically by gene name (case-insensitive)
        citations_map: Optional dict mapping PMID -> num_citations

    Returns:
        Concatenated HTML blocks string
    """
    # Sort by gene name if requested (case-insensitive)
    if sort_by_gene:
        report_dicts = sorted(
            report_dicts, key=lambda x: x.get("Gene", "").lower())

    blocks = []
    for report_dict in report_dicts:
        # Normalize: use 'References' if available, otherwise fall back to 'Reference'
        refs = report_dict.get(
            "References") or report_dict.get("Reference", "")
        refs = _normalize_references(refs)

        block = _gene_data_to_html_block(
            gene=report_dict["Gene"],
            summary=report_dict["Summary"],
            pmid_str=report_dict.get("PMID", ""),
            references=refs,
            note=report_dict.get("Note", ""),
            citations_map=citations_map
        )
        blocks.append(block)

    return "\n".join(blocks)


def build_report_html_page(title: str, gene_blocks_html: str) -> str:
    """Return a complete self-contained HTML document (no external JS/CSS)."""
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>{html.escape(title)}</title>
  <style>
    body {{
      font-family: system-ui, -apple-system, Segoe UI, Roboto, Arial, sans-serif;
      margin: 2rem;
      color: #111;
      background: #fafafa;
    }}
    .container {{
      max-width: 980px;
      margin: 0 auto;
    }}
    h1 {{
      font-size: 1.8rem;
      margin: 0 0 1rem 0;
    }}
    .hint {{
      color: #555;
      margin: 0 0 1.5rem 0;
    }}
    .card {{
      background: #fff;
      border: 1px solid #e6e6e6;
      border-radius: 14px;
      padding: 1.25rem 1.25rem 0.9rem 1.25rem;
      margin: 1rem 0;
      box-shadow: 0 2px 10px rgba(0,0,0,0.04);
    }}
    .card-header {{
      display: flex;
      align-items: baseline;
      justify-content: space-between;
      gap: 1rem;
      margin-bottom: 0.5rem;
    }}
    .gene {{
      font-size: 1.25rem;
      margin: 0;
      letter-spacing: 0.2px;
    }}
    .summary {{
      margin: 0.5rem 0 0.9rem 0;
      line-height: 1.45;
      color: #222;
      white-space: pre-wrap; /* keeps newlines if summary includes them */
    }}
    .note-box {{
      margin: 1rem 0;
      padding: 0.8rem 1rem;
      background: #fff3cd;
      border-left: 3px solid #ffc107;
      border-radius: 0 6px 6px 0;
      color: #856404;
    }}
    .note-box strong {{
      color: #856404;
    }}
    details.refs {{
      border-top: 1px dashed #e5e5e5;
      padding-top: 0.75rem;
      margin-top: 0.25rem;
    }}
    details.refs > summary {{
      cursor: pointer;
      font-weight: 600;
      color: #1f2937;
      list-style: none;
    }}
    details.refs > summary::-webkit-details-marker {{
      display: none;
    }}
    details.refs > summary::before {{
      content: "▸";
      display: inline-block;
      margin-right: 0.5rem;
      transform: translateY(-1px);
    }}
    details.refs[open] > summary::before {{
      content: "▾";
    }}
    details.refs ul {{
      margin: 0.6rem 0 0.4rem 1.2rem;
      padding: 0;
      color: #333;
    }}
    details.refs li {{
      margin: 0.5rem 0;
      line-height: 1.4;
      padding: 0.3rem 0;
      border-bottom: 1px dashed #e5e5e5;
    }}
    details.refs li:last-child {{
      border-bottom: none;
    }}
    /* Style for PMID in reference list */
    details.refs li {{
      font-family: system-ui, -apple-system, Segoe UI, Roboto, Arial, sans-serif;
    }}
    /* Link styling in references */
    details.refs li a {{
      color: #2563eb;
      text-decoration: underline;
    }}
    details.refs li a:hover {{
      color: #1d4ed8;
    }}
    .details-link {{
      font-weight: 600;
      margin-left: 0.5rem;
    }}
    .footer {{
      margin-top: 2rem;
      padding-top: 1rem;
      border-top: 1px solid #e5e5e5;
      color: #666;
      font-size: 0.85rem;
      text-align: center;
    }}
    code {{
      background: #f1f5f9;
      padding: 0.1rem 0.3rem;
      border-radius: 6px;
    }}
  </style>
</head>
<body>
  <div class="container">
    <h1>{html.escape(title)}</h1>
    <p class="hint">Click <b>References</b> to expand/collapse references and more details.</p>

    {gene_blocks_html}

    <div class="footer">
      Generated by <code>GeneKnow</code>
    </div>
  </div>
</body>
</html>
"""


def generate_html_report(
    project_dir: Path,
    report_dicts: list = None,
    title: str = "GeneKnow Discover Report",
    csv_filename: str = "GeneKnow_report.csv",
    output_filename: str = "GeneKnow_report.html",
    sort_by_gene: bool = True,
    citations_map: dict = None
) -> Path:
    """Generate HTML report from GeneKnow discover mode output.

    Can generate from either a list of report dictionaries (preferred for new code)
    or from a CSV file (backward compatible).

    Args:
        project_dir: Project directory containing CSV and output files
        report_dicts: Optional list of report dictionaries with keys: Gene, Summary, 
                     PMID, References (or Reference), Note. If provided, uses this
                     instead of reading from CSV.
        title: HTML page title
        csv_filename: Name of the input CSV file (used if report_dicts not provided)
        output_filename: Name of the output HTML file
        sort_by_gene: If True (default), sort gene blocks alphabetically by gene name

    Returns:
        Path to generated HTML file
    """
    if report_dicts is not None:
        # Generate HTML blocks directly from dictionaries
        gene_blocks_html = report_dicts_to_gene_blocks_html(
            report_dicts, sort_by_gene=sort_by_gene, citations_map=citations_map)
    else:
        # Fall back to CSV reading (backward compatibility)
        csv_path = project_dir / csv_filename

        if not csv_path.exists():
            raise FileNotFoundError(f"CSV file not found: {csv_path}")

        df = pd.read_csv(csv_path)
        df = df.fillna("")
        gene_blocks_html = df_to_gene_blocks_html(
            df, sort_by_gene=sort_by_gene, citations_map=citations_map)

    # Build full page
    page_html = build_report_html_page(
        title=title, gene_blocks_html=gene_blocks_html)

    # Write to project directory
    output_path = project_dir / output_filename
    output_path.write_text(page_html, encoding="utf-8")
    return output_path


def _paper_data_to_html_block(
    gene: str,
    pmid: str,
    reference: str,
    article_summary: str,
    passage_df,
    note: str = "",
    num_citations: str = ""
) -> str:
    """Convert paper review data to HTML block.

    Args:
        gene: Gene name
        pmid: PMID of the paper
        reference: APA format reference
        article_summary: Verified article summary
        passage_df: DataFrame with passage data (Text, Summary columns)
        note: Optional note/error message
        num_citations: Optional citation count string

    Returns:
        HTML block string for the paper review
    """
    gene_escaped = html.escape(str(gene))
    # Create PMID hyperlink (Option A: only number is clickable)
    pmid_clean = html.escape(str(pmid))
    if pmid_clean and pmid_clean != "N/A":
        pmid_link = f'<a href="https://pubmed.ncbi.nlm.nih.gov/{pmid_clean}/" target="_blank">{pmid_clean}</a>'
    else:
        pmid_link = pmid_clean
    # Apply DOI hyperlinks to reference text, preserving allowed HTML tags
    reference_with_links = _make_doi_link(
        _escape_html_except_allowed(str(reference)))
    summary_escaped = html.escape(str(article_summary))
    passage_count = len(passage_df) if passage_df is not None else 0

    # Build citation line
    citation_html = ""
    if num_citations:
        citation_html = f'<br><strong>Cited by:</strong> <b>{html.escape(str(num_citations))}</b>'

    # Build passage cards with dropdowns
    passage_cards = []
    if passage_df is not None and len(passage_df) > 0:
        for _, row in passage_df.iterrows():
            psg_summary = html.escape(str(row.get("summary", "")))
            psg_text = html.escape(str(row.get("text", "")))

            passage_card = f"""
        <div class="passage-card">
          <div class="passage-summary">{psg_summary}</div>
          <details class="passage-details">
            <summary>View Original Text</summary>
            <div class="original-text">{psg_text}</div>
          </details>
        </div>
            """
            passage_cards.append(passage_card)

    passages_html = "\n".join(
        passage_cards) if passage_cards else "<p class='no-passages'>No evidence passages available.</p>"

    # Handle optional note
    note_html = ""
    if note and str(note).strip():
        note_escaped = html.escape(str(note))
        note_html = f'<div class="note-box"><strong>Note:</strong> {note_escaped}</div>'

    return f"""
    <div class="paper-content">
      <div class="reference-box">
        <strong>Reference:</strong> {reference_with_links} <br>
        <strong>PMID:</strong> {pmid_link}{citation_html}
      </div>

      <div class="metadata">
        <span class="passage-count">Passages reviewed: {passage_count}</span>
      </div>

      {note_html}

      <div class="article-summary">
        <h2>Article Summary</h2>
        <p>{summary_escaped}</p>
      </div>

      <div class="passages-section">
        <h2>Evidence Passage Summaries</h2>
        {passages_html}
      </div>
    </div>
    """


def build_paper_html_page(title: str, content_html: str) -> str:
    """Return a complete HTML document for a single paper review.

    Args:
        title: Page title
        content_html: Main content HTML block

    Returns:
        Complete HTML document string
    """
    return f"""<!doctype html>
<html lang="en">
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>{html.escape(title)}</title>
  <style>
    body {{
      font-family: system-ui, -apple-system, Segoe UI, Roboto, Arial, sans-serif;
      margin: 2rem;
      color: #111;
      background: #fafafa;
    }}
    .container {{
      max-width: 900px;
      margin: 0 auto;
    }}
    h1 {{
      font-size: 1.6rem;
      margin: 0 0 1rem 0;
      color: #1f2937;
    }}
    .reference-box {{
      background: #f1f5f9;
      border-left: 3px solid #3b82f6;
      border-radius: 0 6px 6px 0;
      padding: 0.8rem 1rem;
      margin: 1rem 0;
      font-size: 0.95rem;
      line-height: 1.5;
    }}
    .metadata {{
      margin: 0.75rem 0;
      padding: 0.5rem 0;
      border-bottom: 1px solid #e5e5e5;
    }}
    .passage-count {{
      font-size: 0.9rem;
      color: #555;
      font-weight: 500;
    }}
    .note-box {{
      margin: 1rem 0;
      padding: 0.8rem 1rem;
      background: #fff3cd;
      border-left: 3px solid #ffc107;
      border-radius: 0 6px 6px 0;
      color: #856404;
    }}
    .note-box strong {{
      color: #856404;
    }}
    .article-summary {{
      margin: 1.5rem 0;
    }}
    .article-summary h2 {{
      font-size: 1.25rem;
      margin: 0 0 0.75rem 0;
      color: #1f2937;
    }}
    .article-summary p {{
      margin: 0;
      line-height: 1.6;
      color: #222;
      white-space: pre-wrap;
    }}
    .passages-section {{
      margin: 2rem 0 1rem 0;
    }}
    .passages-section h2 {{
      font-size: 1.25rem;
      margin: 0 0 1rem 0;
      color: #1f2937;
    }}
    .passage-card {{
      background: #fff;
      border: 1px solid #e6e6e6;
      border-radius: 10px;
      padding: 1rem 1.25rem;
      margin: 1rem 0;
      box-shadow: 0 2px 6px rgba(0,0,0,0.03);
    }}
    .passage-summary {{
      margin-bottom: 0.75rem;
      line-height: 1.5;
      color: #222;
      font-size: 1rem;
    }}
    details.passage-details {{
      border-top: 1px dashed #e5e5e5;
      padding-top: 0.75rem;
    }}
    details.passage-details > summary {{
      cursor: pointer;
      font-weight: 600;
      color: #1f2937;
      list-style: none;
      font-size: 0.9rem;
    }}
    details.passage-details > summary::-webkit-details-marker {{
      display: none;
    }}
    details.passage-details > summary::before {{
      content: "▸";
      display: inline-block;
      margin-right: 0.5rem;
      transform: translateY(-1px);
    }}
    details.passage-details[open] > summary::before {{
      content: "▾";
    }}
    .original-text {{
      margin-top: 0.75rem;
      padding: 0.75rem;
      background: #f8f9fa;
      border-radius: 6px;
      color: #444;
      line-height: 1.5;
      font-size: 0.9em;
      white-space: pre-wrap;
    }}
    .no-passages {{
      color: #666;
      font-style: italic;
    }}
    .footer {{
      margin-top: 2rem;
      padding-top: 1rem;
      border-top: 1px solid #e5e5e5;
      color: #666;
      font-size: 0.85rem;
      text-align: center;
    }}
    code {{
      background: #f1f5f9;
      padding: 0.1rem 0.3rem;
      border-radius: 6px;
    }}
  </style>
</head>
<body>
  <div class="container">
    <h1>{html.escape(title)}</h1>

    {content_html}

    <div class="footer">
      Generated by <code>GeneKnow</code>
    </div>
  </div>
</body>
</html>
"""


def generate_paper_html_report(
    gene: str,
    pmid: str,
    reference: str,
    article_summary: str,
    passage_df,
    output_path: Path,
    note: str = "",
    num_citations: str = ""
) -> Path:
    """Generate HTML report for a single paper review.

    Args:
        gene: Gene name
        pmid: PMID of the paper
        reference: APA format reference
        article_summary: Verified article summary
        passage_df: DataFrame with passage data (Text, Summary columns)
        output_path: Full path to save the HTML file
        note: Optional note/error message
        num_citations: Optional citation count string

    Returns:
        Path to the generated HTML file
    """
    content_html = _paper_data_to_html_block(
        gene=gene,
        pmid=pmid,
        reference=reference,
        article_summary=article_summary,
        passage_df=passage_df,
        note=note,
        num_citations=num_citations
    )

    page_html = build_paper_html_page(
        title=f"Paper Details - {gene} - PMID: {pmid}",
        content_html=content_html
    )

    output_path.write_text(page_html, encoding="utf-8")
    return output_path


def main() -> None:
    # Example data (no CSV needed) - demonstrates new column format
    df = pd.DataFrame(
        [
            {
                "Gene": "HDAC2",
                "Summary": "HDAC2 is highly expressed and broadly distributed in astrocytes, including their end-feet, consistent with roles in astrocyte structure and metabolism [1,2]. HDAC2, together with HDAC3, regulates FGF21 expression in astrocytes; inhibition of HDAC2/3 increases FGF21 and elongates astrocytic processes, while FGF21 knockdown shortens processes and FGF21 overexpression restores them, indicating an epigenetic mechanism by which these HDACs shape astrocyte morphology and potentially their neurotrophic function [1]. Separately, HDAC2 with HDAC4 regulates expression of genes involved in gliogenesis and in astrocyte reactivity [2]. However, simultaneous deletion of HDAC1 and HDAC2 in vitro in cortical neuronal precursors did not impair astrocytic differentiation, indicating HDAC1/2 are not required for astrocytic differentiation in that experimental context [2].",
                "PMID": "12345\n67890",
                "References": [
                    "[1] Pinheiro, P. S. M., Diniz, L. P., Franco, L. S., Siqueira, M., Gomes, F. C. A. .. (2025). Histone Deacetylases in Neurodegenerative Diseases and Their Potential Role as Therapeutic Targets: Shedding Light on Astrocytes. *Pharmaceuticals (Basel)*, 18, 1471. https://doi.org/10.3390/ph18101471",
                    "[2] Diniz, L. P., Pinheiro, P. S. M., Franco, L. S., Gomes, F. C. A. .. (2025). HDACs in the Brain: From Chromatin Remodeling to Neurodegenerative Disease. *Cells*, 14, 1338. https://doi.org/10.3390/cells14171338"
                ],
                "Note": ""
            },
            {
                "Gene": "NR1H2",
                "Summary": "Astrocytic NR1H2 (LXRβ) in layer V of the medial prefrontal cortex is described as critical for synaptic transmission of pyramidal neurons involved in mood behaviors [1]. Astrocyte-specific deletion of NR1H2 in mice caused anxiety-like, but not depressive-like, behavior, indicating astrocytic NR1H2 is not involved in depressive behavior [1]. Based on these findings, NR1H2/LXRβ in astrocytes is proposed as a potential therapeutic target for treating mood disorders and anxiety-like behavior [1].",
                "PMID": "13579",
                "References": ["[1] Pathak, D., Sriram, K. .. (2023). Neuron-astrocyte omnidirectional signaling in neurological health and disease. *Front Mol Neurosci*, 16, 1169320. https://doi.org/10.3389/fnmol.2023.1169320"],
                "Note": "This is a demo note field"
            },
            {
                "Gene": "SOX9",
                "Summary": "SOX9 specifies astrocytes during development and is expressed in naïve astrocytes [1,2]. After brain or spinal cord injury SOX9 is upregulated in reactive astrocytes and becomes phosphorylated, enhancing nuclear translocation and transcriptional activity that drives aberrant Hk1 upregulation, high-rate astrocytic glycolysis, and excess lactate production [1].",
                "PMID": "24680\n97531",
                "References": [
                    "[1] Chen, Y., Liao, Y., Zhu, H., Wu, Z., Wan, Y., Feng, X., Fan, C., Zhan, D., Cai, H., Cheung, M., Cheung, C. W., Liu, J. A. .. (2025). Sox9 regulation of hexokinase 1 controls neuroinflammatory astrocyte subtypes in a rat model of neuropathic pain. *Nat Commun*, 16, 10249. https://doi.org/10.1038/s41467-025-65092-5",
                    "[2] Kim, J., Yang, H., Kim, S. S., Cho, E., Her, S., Hwang, E. M., Shim, S., Park, J. Y. .. (2025). AldoC BAC-GFP transgenic mice as a reliable model for astrocyte identification and functional studies in the brain. *Mol Brain*, 19, 2. https://doi.org/10.1186/s13041-025-01264-0",
                ],
                "Note": ""
            }
        ]
    )

    # Build HTML
    gene_blocks_html = df_to_gene_blocks_html(df, sort_by_gene=True)
    page_html = build_report_html_page(
        title="GeneKnow Demo Report", gene_blocks_html=gene_blocks_html)

    # Write file
    out_path = Path("gene_report.html")
    out_path.write_text(page_html, encoding="utf-8")
    print(f"Wrote {out_path.resolve()}")


if __name__ == "__main__":
    main()
