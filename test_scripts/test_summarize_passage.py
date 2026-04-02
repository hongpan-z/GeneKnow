from openai import AsyncOpenAI
from geneknow.llm.tracker import GPTUsageTracker
from geneknow.llm.prompts import summarize_passage
from geneknow.processing.text import generate_prompt_insert
from geneknow.core.config import CONFIG
import asyncio
import os


if __name__ == "__main__":
    passage = "Schizophrenia is a chronic and severe psychiatric disorder affecting approximately 1% of the global population, characterized by disrupted synaptic plasticity and brain connectivity. While substantial evidence supports its classification as a neurodevelopmental disorder, non-canonical neurodegenerative features have also been reported, with increasing attention given to astrocytic dysfunction. Overall, in this study, we explore the role of astrocytes as a structural and functional link between neurodevelopment and neurodegeneration in schizophrenia. Specifically, we examine how astrocytes contribute to forming an aberrant substrate during early neurodevelopment, potentially predisposing individuals to later neurodegeneration. Astrocytes regulate neurotransmitter homeostasis and synaptic plasticity, influencing early vulnerability and disease progression through their involvement in Ca 2 ⁺ signaling and dopamine–glutamate interaction—key pathways implicated in schizophrenia pathophysiology. Astrocytes differentiate via nuclear factor I-A, Sox9, and Notch pathways, occurring within a neuronal environment that may already be compromised in the early stages due to the genetic factors associated with the ‘two-hits’ model of schizophrenia. As a result, astrocytes may contribute to the development of an altered neural matrix, disrupting neuronal signaling, exacerbating the dopamine–glutamate imbalance, and causing excessive synaptic pruning and demyelination. These processes may underlie both the core symptoms of schizophrenia and the increased susceptibility to cognitive decline—clinically resembling neurodegeneration but driven by a distinct, poorly understood molecular substrate. Finally, astrocytes are emerging as potential pharmacological targets for antipsychotics such as clozapine, which may modulate their function by regulating glutamate clearance, redox balance, and synaptic remodeling."

    client_async = AsyncOpenAI(
        api_key=os.getenv("OPENAI_API_KEY"))

    tracker = GPTUsageTracker()

    prompt_paramters = {"g_insert": "SOX9",
                        "ct_insert": "astrocyte (aliases:astrocytic)",
                        "client": client_async}

    tracker_lock = asyncio.Lock()

    openai_semaphore = asyncio.Semaphore(CONFIG.OPENAI_SEMAPHORE_LIMIT)

    passage_summary = asyncio.run(summarize_passage(passage, tracker, prompt_paramters,
                                                    tracker_lock, openai_semaphore, model="gpt-5-mini"))

    print(passage_summary)
