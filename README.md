# GeneKnow

GeneKnow is a command-line tool for discovering and inspecting gene functions in specific biological contexts. Given a list of genes and a context (e.g., a cell type or disease), it searches the biomedical literature, retrieves relevant evidence passages using BM25 scoring, and uses LLM-powered pipelines to summarize, verify, and synthesize findings.



## Installation

GeneKnow requires **Python >= 3.13.7**.

```bash
git clone https://github.com/zang-lab/GeneKnow.git
cd GeneKnow
pip install .
```

This installs the `geneknow` (and `GeneKnow`) CLI entry point.

---



## API Keys

GeneKnow requires an **OpenAI API key** to function. This key is used for all LLM operations, including passage summarization, article summary verification, and final synopsis generation.

An **Elsevier API key** is optional. It is only required when using Scopus as the search engine (`--search-engine scopus`). Citation sorting with `--sort-cited` uses Europe PMC `citedByCount` for PubMed and Europe PMC, so no Elsevier key is needed for those engines.

### Setting environment variables

**Linux / macOS (Bash/Zsh)**
```bash
export OPENAI_API_KEY="sk-..."
export ELSEVIER_API_KEY="..."
```

To make them persistent across terminal sessions, add the above lines to your shell profile file (e.g., `~/.bashrc`, `~/.zshrc`, or `~/.bash_profile`), then reload:
```bash
source ~/.bashrc   # or ~/.zshrc
```

**Windows (Command Prompt)**
```cmd
set OPENAI_API_KEY=sk-...
set ELSEVIER_API_KEY=...
```

**Windows (PowerShell)**
```powershell
$env:OPENAI_API_KEY="sk-..."
$env:ELSEVIER_API_KEY="..."
```

### LLM configuration (optional)

GeneKnow uses the OpenAI Responses API. The model and client behavior can be configured with environment variables or CLI flags (`--model` / `--base-url`).

| Variable | Default | Description |
|----------|---------|-------------|
| `OPENAI_API_KEY` | — | **Required.** OpenAI API key. |
| `OPENAI_MODEL` | `gpt-5-mini` | Model used for all LLM calls. Overridden by `--model`. |
| `OPENAI_BASE_URL` | OpenAI API | Optional OpenAI-compatible base URL. Overridden by `--base-url`. |
| `OPENAI_TIMEOUT` | `120` | Request timeout in seconds. |
| `OPENAI_MAX_RETRIES` | `3` | SDK retry count for failed requests. |
| `OPENAI_SEMAPHORE_LIMIT` | `100` | Maximum concurrent LLM requests. |

`OPENAI_MODEL` must support the Responses API and Structured Outputs (`text.format` with JSON Schema), such as the `gpt-4o-mini`, `gpt-4.1`, or `gpt-5` families. OpenAI-compatible endpoints set via `OPENAI_BASE_URL` must support these features as well.

---



## Usage

GeneKnow provides two subcommands: `discover` and `inspect`.

### Discover mode

Automatically search the literature and synthesize a synopsis per gene.

**Example**

Discover the roles three interested genes play in prostate cancer.

```bash
geneknow discover \
  -g FOXA1 HOXB13 BRCA1 \
  -c "prostate cancer" PCa \
  -n PCa \
  --max-papers 5
```

**Key arguments**

| Argument | Description |
|----------|-------------|
| `-g, --genes` | Space-separated gene specs: `GENE`, `GENE:ALIAS1:ALIAS2` (recommended), or a quoted `"GENE,ALIAS1,ALIAS2"` / `"(GENE, ALIAS1, ALIAS2)"` group. Mixing is allowed (e.g., `-g SOX9 PAX3-FOXO1:P3F`). Overrides `-G` if both are provided. |
| `-G, --genes-file` | Path to a file with one gene spec per line (same grammar as `-g`). Ignored if `-g/--genes` is provided. |
| `-c, --context` | **Required.** Space-separated context aliases (e.g., `-c "prostate cancer" PCa`). |
| `-n, --name` | **Required.** Project name (alphanumeric, hyphens, underscores only). Output goes to `outdir/name/`. |
| `-o, --outdir` | Output directory. Defaults to the current directory. |
| `-s, --species` | Species for gene-alias lookup. Default: `human`. |
| `--model` | OpenAI model to use. Default: `OPENAI_MODEL` or `gpt-5-mini`. |
| `--base-url` | Optional OpenAI-compatible base URL. Default: `OPENAI_BASE_URL` or the OpenAI API. |
| `--max-papers` | Max papers to review per gene. Default: `3`. |
| `--max-passages` | Max evidence passages to review per paper. Default: `3`. |
| `--search-engine` | `pubmed` (default), `europepmc`, or `scopus`. Requires `ELSEVIER_API_KEY` when using Scopus. |
| `--search-limit` | Max papers to fetch from the search engine per gene. Default: `25`. |
| `--sort-cited` | After fetching `search-limit` number of most relevant papers, `geneknow` reviews the most relevant `max-papers` by default. By setting this flag, `geneknow` will first sort results by citation count, thus the most cited papers among the `search-limit` number of most relevant papers are reviewed. |
| `--auto-alias` | Enable automatic gene alias matching via NCBI Gene. |
| `--max-aliases` | Max number of NCBI gene aliases per gene, including the official symbol. Explicit aliases from the gene spec are always kept. Default: `2`. |
| `--prerun` | Run search and retrieval only (no LLM work) and write `prerun_report.csv`. |
| `--local-fulltext-dir` | Folder of manually downloaded `.xml`, `.txt`, or `.md` full texts, matched by PMCID. |
| `--save-xml` | Save API-downloaded full-text XML files to `<outdir>/<name>/fulltext/`. |
| `-N, --suffix-not-allowed` | Disable suffix matching on context terms (e.g., plurals). Only exact context terms will be used. This does not affect gene-name suffix handling. |

---



### Inspect mode

Deep-dive into a single paper specified by PMID or PMCID.

**Example**

Summarize the functional role of FOXA1 in prostate cancer based on a specific paper (PMID: 40570057).

```bash
geneknow inspect \
  -g FOXA1 \
  -c "prostate cancer" PCa \
  --pmid 40570057 \
  -n foxa1_PCa
```

**Key arguments**

| Argument | Description |
|----------|-------------|
| `-g, --genes` | Space-separated gene specs: `GENE`, `GENE:ALIAS1:ALIAS2` (recommended), or a quoted `"GENE,ALIAS1,ALIAS2"` / `"(GENE, ALIAS1, ALIAS2)"` group. Mixing is allowed (e.g., `-g SOX9 PAX3-FOXO1:P3F`). Overrides `-G` if both are provided. |
| `-G, --genes-file` | Path to a file with one gene spec per line (same grammar as `-g`). Ignored if `-g/--genes` is provided. |
| `-c, --context` | **Required.** Space-separated context aliases (e.g., `-c "prostate cancer" PCa`). |
| `-n, --name` | **Required.** Project name (alphanumeric, hyphens, underscores only). Output goes to `outdir/name/`. |
| `-o, --outdir` | Output directory. Defaults to the current directory. |
| `-s, --species` | Species for gene-alias lookup. Default: `human`. |
| `--model` | OpenAI model to use. Default: `OPENAI_MODEL` or `gpt-5-mini`. |
| `--base-url` | Optional OpenAI-compatible base URL. Default: `OPENAI_BASE_URL` or the OpenAI API. |
| `--max-passages` | Max evidence passages to review per paper. Default: `3`. |
| `--pmid` | PubMed ID of the target paper. |
| `--pmcid` | PubMed Central ID of the target paper. |
| `--auto-alias` | Enable automatic gene alias matching via NCBI Gene. |
| `--max-aliases` | Max number of NCBI gene aliases per gene, including the official symbol. Explicit aliases from the gene spec are always kept. Default: `2`. |
| `--prerun` | Run retrieval only (no LLM work) and write `prerun_report.csv`. |
| `--local-fulltext-dir` | Folder of manually downloaded `.xml`, `.txt`, or `.md` full texts, matched by PMCID. |
| `--save-xml` | Save API-downloaded full-text XML files to `<outdir>/<name>/fulltext/`. |
| `-N, --suffix-not-allowed` | Disable suffix matching on context terms (e.g., plurals). Only exact context terms will be used. This does not affect gene-name suffix handling. |

---



## Prerun and local full text

`--prerun` performs search and retrieval without any LLM work. It does not require `OPENAI_API_KEY` and writes `<outdir>/<name>/prerun_report.csv`. Discover prerun logs each search result and retrieval outcome. Inspect prerun logs the target paper and per-gene passage retrieval. API-downloaded XML files are saved as `PMC<digits>.xml` to `<outdir>/<name>/fulltext/` only when `--save-xml` is provided; `--local-fulltext-dir` remains an input-only location. Existing files are never overwritten. `--save-xml` also persists API-downloaded XML during regular discover and inspect runs. The `prerun_report.csv` `SavedXML` column records the saved path.

Manually downloaded full texts can be placed in a folder and passed with `--local-fulltext-dir`. When that folder is provided, GeneKnow checks it first and then falls back to Europe PMC and PMC Open Access. Supported names:

```text
PMC1234567.xml
PMC1234567.1.xml
PMC1234567.txt
PMC1234567.md
```

Prefixes and extensions are case-insensitive and folders are scanned recursively. If several files exist for one PMCID, `.xml` is preferred over `.md`, then `.txt`; the highest version suffix wins otherwise.

A non-strict template for local `.txt` or `.md` files is available at [`docs/local_fulltext_template.md`](docs/local_fulltext_template.md). 

---



## Output

Results are saved under `outdir/name/`:

### Discover output
- `GeneKnow_report.csv` — Summary report per gene; `QueryID` is the 1-based
  position of the gene in the input list
- `GeneKnow_report.html` — HTML report
- `html/` — Paper-level HTML reports
- `synopses/` — Gene-level synthesized synopses
- `article_summaries/` — Per-paper summaries
- `article_summaries/intermediate/` — Unrevised summaries and revision CSVs per reviewed paper
- `evidence_passages/` — Retrieved evidence passages with BM25 scores
- `token_usage.csv` — LLM token usage per gene
- `geneknow.log` — Detailed run log (`DEBUG` and above, including tracebacks)
- `error_genes.txt` — Genes that encountered errors (if any)
- `fulltext/` — XML files saved when `--save-xml` is used

### Inspect output
- `GeneKnow_report.csv` — Summary report per gene; `QueryID` is the 1-based
  position of the gene in the input list
- `intermediate/` — Unrevised summary and revision CSV for the target paper
- `evidence_passages/` — Retrieved evidence passages with BM25 scores
- `token_usage.csv` — LLM token usage per gene
- `geneknow.log` — Detailed run log (`DEBUG` and above, including tracebacks)
- `error_genes.txt` — Genes that encountered errors (if any)
- `fulltext/` — XML files saved when `--save-xml` is used

### Prerun output
- `prerun_report.csv` — Search/retrieval status (`Mode` column records `discover` or `inspect`)
- `geneknow.log` — Detailed run log (`DEBUG` and above, including tracebacks)
- `fulltext/` — XML files saved when `--save-xml` is used

The `intermediate/` artifacts are an audit trail for the claim-verification step. `*_unrevised_summary.txt` is the summary before revisions, and `*_revisions.csv` lists the applied changes (`id`, `old`, `new`; an empty `new` means the claim was deleted).


## License statement
This work is licensed under a [Creative Commons Attribution-NonCommercial-NoDerivatives 4.0 International License](http://creativecommons.org/licenses/by-nc-nd/4.0/).
