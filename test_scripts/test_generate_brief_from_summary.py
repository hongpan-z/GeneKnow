
import asyncio
import os
from openai import AsyncOpenAI
from geneknow.core.config import CONFIG
from geneknow.llm.prompts import generate_brief_from_summary
from geneknow.llm.tracker import GPTUsageTracker

if __name__ == "__main__":
    # summary = """SOX9 specifies astrocytes during development and, in adults, is specifically expressed in naïve astrocytes and upregulated in reactive astrocytes after brain or spinal cord injury. SOX9 transcriptionally regulates hexokinase 1 (Hk1) and maintains basal Hk1 levels in naïve animals. Injury- or nerve damage–triggered SOX9 phosphorylation enhances SOX9 nuclear translocation and transcriptional activity, causing Hk1 upregulation and increased astrocytic glycolytic flux. Aberrantly high HK1 activity drives excessive lactate production, and lactate-mediated H3K9la alters gene expression toward pro-inflammatory, neurotoxic transcriptional modules. This mechanism promotes neuroinflammatory astrocyte subsets. Phosphorylated SOX9 induces Astro 2, which represents a neurodegenerative and demyelinating astrocyte subtype. The SOX9 phosphorylation–triggered Hk1 activation and lactate-mediated H3K9la mechanism reduces beneficial astrocyte populations and contributes to neuropathic pain development in the dorsal horn. Modulating the SOX9–Hk1–H3K9la axis dampens neuroinflammatory astrocyte subsets and provides pain relief."""

    summary = "Overexpression of PAX5 in primary mouse B cells increased AID expression. PAX5 also promotes differentiation and survival of mature B cells. PAX5 is predominantly SUMO1-conjugated in GC B cells at lysine 257 and SENP1 mediates PAX5 deSUMOylation at K257. SENP1 binds PAX5 in co-transfection assays. Overexpression of wild-type SENP1 eliminated the SUMOylated PAX5 band while the catalytic C603S mutant did not. SENP1 knockdown increased SUMOylated PAX5 and SENP1 deficiency in iGB cultures raised endogenous SUMO1-conjugated PAX5 relative to wild type. The diminished PAX5 protein level in SENP1-deficient germinal center B cells suggests that SENP1-mediated PAX5 deSUMOylation might influence PAX5 protein stability. SUMOylation suppressed PAX5 promotion of AID expression and CSR. Overexpression of PAX5 increased AID and IgG1+ CSR and the SUMOylation-deficient K257R mutant produced higher AID and CSR. Forced expression of the K257R mutant of PAX5 enhanced class-switch recombination in B cells. AID overexpression rescued CSR in SENP1 knockout B cells. These findings imply increasing PAX5 can reverse SENP1-deficiency–linked humoral impairment."

    tracker = GPTUsageTracker()

    client_async = AsyncOpenAI(
        api_key=os.getenv("OPENAI_API_KEY"))

    prompt_paramters = {"g_insert": "PAX5",
                        "ct_insert": "B cell",
                        "client": client_async}

    tracker_lock = asyncio.Lock()

    openai_semaphore = asyncio.Semaphore(CONFIG.OPENAI_SEMAPHORE_LIMIT)

    brief_obj = asyncio.run(generate_brief_from_summary(
        summary,
        prompt_paramters,
        tracker,
        tracker_lock,
        openai_semaphore,
        CONFIG.DEFAULT_MODEL
    ))

    print(f"Input Summary: {summary}")
    print(f"Output Brief Object: {brief_obj}")
    if brief_obj:
        print(f"Type: {brief_obj.get('type')}")
        print(f"Brief: {brief_obj.get('brief')}")
