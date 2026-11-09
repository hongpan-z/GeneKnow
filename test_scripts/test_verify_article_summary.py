from openai import AsyncOpenAI
from geneknow.llm.tracker import GPTUsageTracker
from geneknow.llm.prompts import verify_article_summary
import pandas as pd
from geneknow.core.config import CONFIG
import asyncio
import os

if __name__ == "__main__":
    target_summary = "SOX9 specifies astrocytes during development. After injury, phosphorylated SOX9 increases HK1 transcription and astrocytic glycolytic flux. Elevated lactate drives H3K9la that shifts gene expression toward neurotoxic, pro‑inflammatory astrocyte subsets. This contributes to loss of beneficial astrocytes and neuropathic pain"

    passages = pd.Series(["SOX9 specifies astrocytes during development and, in adults, is specifically expressed in naïve astrocytes and upregulated in reactive astrocytes after brain or spinal cord injury. SOX9 transcriptionally regulates hexokinase 1 (Hk1) and maintains basal Hk1 levels in naïve animals. Injury- or nerve damage–triggered SOX9 phosphorylation enhances SOX9 nuclear translocation and transcriptional activity, causing Hk1 upregulation and increased astrocytic glycolytic flux. Aberrantly high HK1 activity drives excessive lactate production, and lactate-mediated H3K9la alters gene expression toward pro-inflammatory, neurotoxic transcriptional modules. This mechanism promotes neuroinflammatory astrocyte subsets. Phosphorylated SOX9 induces Astro 2, which represents a neurodegenerative and demyelinating astrocyte subtype. The SOX9 phosphorylation–triggered Hk1 activation and lactate-mediated H3K9la mechanism reduces beneficial astrocyte populations and contributes to neuropathic pain development in the dorsal horn. Modulating the SOX9–Hk1–H3K9la axis dampens neuroinflammatory astrocyte subsets and provides pain relief."])

    tracker = GPTUsageTracker()

    client_async = AsyncOpenAI(
        api_key=os.getenv("OPENAI_API_KEY"))

    prompt_paramters = {"g_insert": "SOX9",
                        "ct_insert": "astrocyte (aliases:astrocytic)",
                        "client": client_async}

    tracker_lock = asyncio.Lock()

    openai_semaphore = asyncio.Semaphore(CONFIG.OPENAI_SEMAPHORE_LIMIT)

    revised_summary = asyncio.run(verify_article_summary(target_summary, passages, tracker,
                                  prompt_paramters, tracker_lock, openai_semaphore, model=CONFIG.DEFAULT_MODEL, verbose=True))
