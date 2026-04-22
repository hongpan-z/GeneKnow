# GeneKnow

GeneKnow is a command-line tool for discovering and inspecting gene functions in specific biological contexts. Given a list of genes and a context (e.g., a cell type or disease), it searches the biomedical literature, retrieves relevant evidence passages using BM25 scoring, and uses LLM-powered pipelines to summarize, verify, and synthesize findings.



## Installation

GeneKnow requires **Python >= 3.13.7**.

```bash
git clone https://github.com/hongpan-uva/GeneKnow.git
cd GeneKnow
pip install .
```

This installs the `geneknow` (and `GeneKnow`) CLI entry point.

---



## API Keys

GeneKnow requires an **OpenAI API key** to function. This key is used for all LLM operations, including passage summarization, article summary verification, and final synopsis generation.

An **Elsevier API key** is optional. It is only required if you want to sort search results by citation count (`--sort cited`) or if you choose to use Scopus as your search engine (`--search-engine scopus`). For standard relevance-based searches via PubMed or Europe PMC, you do not need to provide this key.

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
| `-g, --genes` | Space-separated gene symbols (e.g., `-g FOXA1 HOXB13`). Overrides `-G` if both are provided. |
| `-G, --genes-file` | Path to a file with one gene symbol per line. |
| `-c, --context` | Space-separated context aliases (e.g., `-c "prostate cancer" PCa`). |
| `-n, --name` | **Required.** Project name (alphanumeric, hyphens, underscores only). Output goes to `outdir/name/`. |
| `-o, --outdir` | Output directory. Defaults to current directory. |
| `-s, --species` | Species for gene-alias lookup. Default: `human`. |
| `--max-papers` | Max papers to review per gene. Default: `3`. |
| `--max-passages` | Max evidence passages per paper. Default: `3`. |
| `--search-engine` | `pubmed` (default), `europepmc`, or `scopus`. |
| `--sort` | `relevance` (default) or `cited`. `cited` requires `ELSEVIER_API_KEY`. |
| `-E, --exact-gene-name` | Disable automatic alias matching. |
| `-N, --suffix-not-allowed` | Do not allow suffixes on context terms (e.g., plurals). |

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
  -n brca1_PCa
```

**Key arguments**

| Argument | Description |
|----------|-------------|
| `-g, --genes` | Genes to inspect. |
| `-G, --genes-file` | Path to a gene list file. |
| `-c, --context` | Context aliases. |
| `-n, --name` | **Required.** Project name. |
| `-o, --outdir` | Output directory. |
| `-s, --species` | Species for alias lookup. Default: `human`. |
| `--max-passages` | Max passages to review. Default: `3`. |
| `--pmid` | PubMed ID of the target paper. |
| `--pmcid` | PubMed Central ID of the target paper. |
| `-E, --exact-gene-name` | Disable automatic alias matching. |
| `-N, --suffix-not-allowed` | Do not allow suffixes on context terms. |

---



## Output

Results are saved under `outdir/name/`:

- `GeneKnow_report.csv` — Summary report per gene
- `GeneKnow_report.html` — HTML report (discover mode)
- `token_usage.csv` — LLM token usage per gene
- `synopses/` — Gene-level synthesized synopses (discover mode)
- `article_summaries/` — Per-paper summaries (discover mode)
- `evidence_passages/` — Retrieved evidence passages with BM25 scores
- `html/` — Paper-level HTML reports (discover mode)
- `error_genes.txt` — List of genes that encountered errors (if any)
