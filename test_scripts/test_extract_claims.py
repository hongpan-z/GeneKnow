from openai import AsyncOpenAI
from geneknow.llm.tracker import GPTUsageTracker
from geneknow.llm.prompts import extract_claims
import pandas as pd
from geneknow.core.config import CONFIG
import asyncio
import os

if __name__ == "__main__":
    summary = "SOX9 specifies astrocytes during development. In adults, injury‑triggered SOX9 phosphorylation enhances nuclear translocation. It upregulates HK1. HK1-driven glycolysis elevates lactate that induces H3K9la, driving neuroinflammatory Astro2 and neuropathic pain."

    tracker = GPTUsageTracker()

    client_async = AsyncOpenAI(
        api_key=os.getenv("OPENAI_API_KEY"))

    prompt_paramters = {"g_insert": "SOX9",
                        "ct_insert": "astrocyte (aliases:astrocytic)",
                        "client": client_async}

    tracker_lock = asyncio.Lock()

    openai_semaphore = asyncio.Semaphore(CONFIG.OPENAI_SEMAPHORE_LIMIT)

    claims = asyncio.run(extract_claims(
        summary,
        client_async,
        openai_semaphore,
        tracker,
        tracker_lock,
        CONFIG.DEFAULT_MODEL,
        max_attempts=2
    ))

    print(claims)
