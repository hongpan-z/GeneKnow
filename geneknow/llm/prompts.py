from openai import AsyncOpenAI
from geneknow.llm.tracker import GPTUsageTracker
from geneknow.processing.text import generate_prompt_insert, jaccard_similarity
import json
import jsonschema
from typing import Any, Iterable, Mapping, Tuple
import asyncio
import pandas as pd

CLAIM_SCHEMA = {
    "title": "ClaimsObject",
    "type": "array",
    "items": {
        "type": "object",
        "required": ["id", "claim"],
        "additionalProperties": False,
        "properties": {
            "id": {"type": "integer"},
            "claim": {"type": "string"}
        }
    }
}

VERI_SCHEMA = {
    "title": "VeriObject",
    "type": "array",
    "items": {
        "type": "object",
        "required": ["id", "flag", "new"],
        "additionalProperties": False,
        "properties": {
            "id": {"type": "integer"},
            "flag": {"type": "string", "enum": ["yes", "no", "partial"]},
            "new": {"type": "string"}
        }
    }
}

CATEGORY_SCHEMA = {
    "title": "CategoryObject",
    "type": "array",
    "items": {
        "type": "object",
        "required": ["id", "claim", "category"],
        "additionalProperties": False,
        "properties": {
            "id": {"type": "integer"},
            "claim": {"type": "string"},
            "category": {"type": "string", "enum": ["role", "context", "mechanism", "outcome", "other"]}
        }
    }
}


def has_sequential_ids(items: Iterable[Mapping[str, Any]]) -> Tuple[bool, str]:
    """Check if a list of dicts has sequential integer IDs starting from 1."""
    items_list = list(items)
    n = len(items_list)
    ids = []
    for i, d in enumerate(items_list):
        v = d["id"]
        # check if ids are integers
        if isinstance(v, bool) or not isinstance(v, int):
            return False
        ids.append(v)
    ids_set = set(ids)
    # check if ids are duplicates
    if len(ids_set) != n:
        return False
    expected = set(range(1, n + 1))
    # check if ids are sequential
    if ids_set != expected:
        missing = sorted(expected - ids_set)
        extra = sorted(ids_set - expected)
        return False
    return True


async def summarize_passage(passage: str, tracker: GPTUsageTracker, prompt_paramters: dict, tracker_lock, semaphore, model="gpt-5-mini"):
    """
    Ask GPT-5 to summarize the facts that involve both gene and cell_type only based on a given passage.
    If no function is revealed, return "no function revealed".
    """
    gene = prompt_paramters["g_insert"]
    cell_type = prompt_paramters["ct_insert"]
    client = prompt_paramters["client"]

    async with semaphore:
        response = await client.responses.create(
            model=model,
            input=[{"role": "system",
                    "content": "You are a concise academic assistant. You summarize ONLY from the provided context. Do not add facts or world knowledge. Use plain English, avoid speculation."},
                   {"role": "developer",
                    "content": f"""
Instructions:
- Summarize the role and functions {gene} plays in {cell_type}, in <100 words.
- Prioritize HIGH-LEVEL statements and specific role first (e.g., "key regulator," "specifies," "required for," "drives {cell_type} identity/specification").
- Prefer causal/mechanistic language ONLY when the passage explicitly mentioned. Use verbs like "specifies," "is required for," "drives," "promotes," "represses," "maintains," "mediates," or "regulates."
- If the passage is observational only (expression, correlation, co-localization), use observational language: "{gene} is (specifically) expressed/enriched in {cell_type}" or "correlates with {cell_type} state."
- Preserve key context and conditions stated in the passage (do not omit), for example: developmental stage, disease/injury state, adult vs embryonic, species, tissue/region, and experimental context.
- Structure logically when supported (biological role & setting → molecular mechanism → downstream cellular consequences → system-level outcome).
- Interpret the text literally, and do not add, assume or generalize beyond the passage. (e.g. do not add context or conditions that were not explicitly mentioned in the original text.)
- Output plain text only.
- If the passage is methods/figure legend/references, or no {gene}-{cell_type} relationship, respond: no function revealed
                    """},
                   {"role": "user",
                    "content": [
                        {"type": "input_text", "text": f"Read the following passage and determine if it describes a function of {gene} in {cell_type}."
                         },
                        {"type": "input_text", "text": passage}
                    ]
                    }]
        )

    async with tracker_lock:
        tracker.update(response.usage)

    return response.output_text


async def summarize_article(passage_summaries, tracker: GPTUsageTracker, prompt_paramters: dict, tracker_lock, semaphore, model="gpt-5-mini"):
    """
    Combine multiple summaries into a final summary.
    If all summaries are 'no function revealed', return 'no function revealed'.
    passages: an Series or List of passage summaries
    """
    gene = prompt_paramters["g_insert"]
    cell_type = prompt_paramters["ct_insert"]
    client = prompt_paramters["client"]

    if len(passage_summaries) == 0:
        return "no function revealed"
    if len(passage_summaries) == 1:
        return passage_summaries.iloc[0]

    async with semaphore:
        response = await client.responses.create(
            model=model,
            input=[{"role": "system",
                    "content": "You are a concise academic assistant. You summarize ONLY from the provided context. Do not add facts or world knowledge. Use plain English, avoid speculation."},
                   {"role": "developer",
                    "content": f"""
Instructions:
- Merge summaries split by '-' into one summary, remove redundancy (<150 words).
- Focus on claims involving {gene} and {cell_type}.
- Stay faithful to the text: do not add or infer details; keep explicit conditions and contexts when stated (e.g. “stage”, “disease”, “model”). You may reorganize for clarity.
- Structure logically when supported ({gene} funtional role & setting → molecular mechanism → downstream cellular consequences → system-level outcome).
- Write in concise sentences; avoid long multi-clause sentences.
- Use explicit subjects and avoid ambiguous pronouns or demonstratives such as “these cells”, "this mechanism".
- Use strong causal verbs only if explicitly supported.
- Write as flowing prose (no bullet points, no section headers, no title).
- Avoid stacking multiple causal steps in one sentence (max two clear causal step per sentence).
- Return plain text only.
                    """},
                   {"role": "user",
                    "content": [
                        {"type": "input_text", "text": f"Merge the following summaries together into a single summary"
                         },
                        {"type": "input_text", "text":
                            chr(10).join("- " + s for s in passage_summaries)}
                    ]
                    }]
        )

    async with tracker_lock:
        tracker.update(response.usage)
    # print(response.model_dump_json(indent=2))
    return response.output_text


async def extract_claims(
    summary: str,
    client: AsyncOpenAI,
    semaphore: asyncio.Semaphore,
    tracker: GPTUsageTracker,
    tracker_lock: asyncio.Lock,
    model: str = "gpt-5-mini",
    max_attempts: int = 2
) -> list:
    """
    Extract atomic, checkable claims from a summary text.

    Args:
        summary: The text to extract claims from
        client: AsyncOpenAI client instance
        semaphore: Semaphore for rate limiting
        tracker: GPT usage tracker
        tracker_lock: Lock for thread-safe tracker updates
        model: GPT model to use
        max_attempts: Maximum number of retry attempts

    Returns:
        List of claim dictionaries with format [{"id": int, "claim": str}, ...]
        Returns empty list if extraction fails or no claims found.
    """
    print("Extracting claims from summary")
    n_attempts = max_attempts

    while n_attempts > 0:
        n_attempts -= 1
        async with semaphore:
            response = await client.responses.create(
                model=model,
                input=[{"role": "system",
                        "content": "You are a claim extractor. Extract atomic, checkable claims that (1) preserve the original meaning, (2) add no external info, (3) avoid redundancy/overlap, and (4) collectively cover the entire source."},
                       {"role": "developer",
                        "content": """
    A claim is defined as one proposition anchored to a single subject–predicate relationship.
    Instructions:
    - Extract atomic, checkable claims that exactly reflect the source—no external facts, inference, or speculation.
    - Do not split parallel facts that share the same subject and predicate; keep coordinated objects (e.g., A, B, and C) within one claim.
    - Split only when the subject, predicate, or causal relationship changes.
    - Preserve hedging/negation/conditions, entity names/aliases as written, and any numbers, units, directions, or temporal cues.
    - Replace all pronouns and demonstratives such as “this population”, “these cells” with the full explicit entity name described in the source text.
    - Use the fewest non-overlapping claims needed to fully cover the text.
    - Return the extracted claims with sequential ids in a JSON array, example:
    [
        {
            "id" : 1,
            "claim" : "claim1"
        },
        {
            "id" : 2,
            "claim" : "claim2"
        },
        {
            "id" : 3,
            "claim" : "claim3"
        }
    ]
    - Retrun the following blank JSON array, if no claims was extracted or the source text is blank:
    []
                                    """},
                       {"role": "user",
                        "content": [
                            {"type": "input_text", "text": "Extract checkable claims from the following summary"
                             },
                            {"type": "input_text", "text":
                             "Summary to extract: " + summary},
                        ]
                        }]
            )

        async with tracker_lock:
            tracker.update(response.usage)
        claims = json.loads(response.output_text)

        # Validate output format
        try:
            jsonschema.validate(instance=claims, schema=CLAIM_SCHEMA)
        except jsonschema.exceptions.ValidationError:
            continue

        # Check if ids are sequential
        if not has_sequential_ids(claims):
            continue

        return claims

    print("Failed to extract claims after all attempts")
    return []


async def verify_claims_against_passage(
    claims: list,
    passage: str,
    client: AsyncOpenAI,
    semaphore: asyncio.Semaphore,
    tracker: GPTUsageTracker,
    tracker_lock: asyncio.Lock,
    model: str = "gpt-5-mini",
    max_attempts: int = 2
) -> list:
    """
    Verify claims against a single evidence passage.

    Args:
        claims: List of claim dictionaries [{"id": int, "claim": str}, ...]
        passage: Evidence passage text
        client: AsyncOpenAI client instance
        semaphore: Semaphore for rate limiting
        tracker: GPT usage tracker
        tracker_lock: Lock for thread-safe tracker updates
        model: GPT model to use
        max_attempts: Maximum number of retry attempts

    Returns:
        List of verification reports with format:
        [{"id": int, "support": "yes"/"no"/"partial", "new": str}, ...]
        Returns empty list if verification fails.
    """
    print("Verifying valid passage: " + passage[0:30] + "...")
    n_attempts = max_attempts

    while n_attempts > 0:
        n_attempts -= 1
        async with semaphore:
            response = await client.responses.create(
                model=model,
                input=[{"role": "system",
                        "content": "You are acdemic fact checker. You verify the authenticity and accuracy of claims based on the given evidence. Do not add facts or world knowledge that are not mentioned by the evidence"},
                       {"role": "developer",
                        "content": """
    Instructions:
    - Read the evidence passage between <evidence> and </evidence>
    - Read a JSON format claim list between <JSON> and </JSON>
    - Go through the claims, judge whether each claim is supported by the evidence or not.
    - If a claim is completely supported by the evidence, flag it as "yes".
    - If a claim does not contain any relevant phrases in the evidence, flag it as "no".
    - Flag a claim as "partial" and return a revised new claim when:
        * a claim is mostly supported, but lacks necessary conditons (e.g. developmental stage, disease, tissue)
        * the subject being referred to is unclear (e.g. These genes induce ...)
        * a claim is highly relevant to the evidence but inaccurate, (e.g. wrong subject, inaccurate predicate)
    - If one claim is unsupported, or completely supported without any necessay revisions, do not return a new claim.
    - Avoid making inferences based on anything other than the evidence.
    - Return the claim ids, support judgement, and revised claims in a JSON array, 
    template:
    [{"id": <same>, "flag": <yes or no or partial>, "new": <new claim>},...]
    example:
    [
    {
        "id" : 1,
        "flag" : "yes",
        "new": ""
    },
    {
        "id" : 2,
        "flag" : "no",
        "new": ""
    },
    {
        "id" : 3,
        "flag" : "partial",
        "new": "Gene A is specifically expressed in cell type B during early development"
    }
    ]
    - Retrun the following blank JSON array, if no claims was extracted or the source text is blank:
    []
                                    """},
                       {"role": "user",
                        "content": [
                            {"type": "input_text", "text": "Identify whether the claims are completely/partially/not supported by the evidence"
                             },
                            {"type": "input_text", "text":
                             "<JSON>\n" + json.dumps(claims) + "\n</JSON>"},
                            {"type": "input_text", "text":
                             "<evidence>\n" + passage + "\n</evidence>"}
                        ]
                        }]
            )

        veri_report = json.loads(response.output_text)

        async with tracker_lock:
            tracker.update(response.usage)

        # Validate output format
        try:
            jsonschema.validate(instance=veri_report, schema=VERI_SCHEMA)
        except jsonschema.exceptions.ValidationError:
            continue

        # Check if ids are sequential
        if not has_sequential_ids(veri_report):
            continue

        # Check if report length matches claim length
        if len(claims) != len(veri_report):
            continue

        return veri_report

    return []


async def verify_claims_against_passages(
    claims: list,
    passages: pd.Series,
    client: AsyncOpenAI,
    semaphore: asyncio.Semaphore,
    tracker: GPTUsageTracker,
    tracker_lock: asyncio.Lock,
    model: str = "gpt-5-mini"
) -> list:
    """
    Verify claims against multiple evidence passages in parallel.

    Args:
        claims: List of claim dictionaries
        passages: Pandas Series of passage texts
        client: AsyncOpenAI client instance
        semaphore: Semaphore for rate limiting
        tracker: GPT usage tracker
        tracker_lock: Lock for thread-safe tracker updates
        model: GPT model to use

    Returns:
        List of verification reports (one per passage).
        Each report is a list of dicts: [{"id": int, "flag": str, "new": str}, ...]
        Returns empty list if any verification fails.
    """
    tasks = [
        verify_claims_against_passage(
            claims, passage, client, semaphore, tracker, tracker_lock, model
        )
        for passage in passages
    ]
    veri_report_list = await asyncio.gather(*tasks, return_exceptions=True)

    # Check for failures
    if any(isinstance(vr, Exception) or len(vr) == 0 for vr in veri_report_list):
        return []

    return veri_report_list


def classify_claims(claims: list, veri_report_list: list) -> dict:
    """
    Classify claims based on verification reports.

    Args:
        claims: List of claim dictionaries
        veri_report_list: List of verification reports from passages

    Returns:
        Dictionary with classification results:
        - "delete_cids": List of claim IDs with all "no" flags (not supported by any report)
        - "revise_cids": List of claim IDs with no "yes" but at least one "partial"
        - "keep_cids": List of claim IDs with at least one "yes" flag (completely supported)
        Each list contains 1-indexed claim IDs.
    """
    delete_cids = []
    revise_cids = []
    keep_cids = []

    # cid: claim id, start from 1
    for cid in range(1, len(claims) + 1):
        # Check if any report completely supports this claim
        any_yes = any(vr[cid - 1]["flag"] == 'yes' for vr in veri_report_list)
        # Check if no report supports this claim at all
        all_no = all(vr[cid - 1]["flag"] == 'no' for vr in veri_report_list)

        if any_yes:
            keep_cids.append(cid)
        elif all_no:
            delete_cids.append(cid)
        else:
            # No "yes" but at least one "partial" (or other non-no)
            revise_cids.append(cid)

    return {"delete_cids": delete_cids, "revise_cids": revise_cids, "keep_cids": keep_cids}


def generate_revision_list(
    claims: list,
    veri_report_list: list,
    classification: dict
) -> tuple:
    """
    Generate revision list and final claims list from classification results.

    Args:
        claims: List of claim dictionaries with format [{"id": int, "claim": str}, ...]
        veri_report_list: List of verification reports from passages
        classification: Dictionary with keys "delete_cids", "revise_cids", "keep_cids",
            each containing list of claim IDs (1-indexed)

    Returns:
        Tuple of two lists:
        - revision_list: [{"id": cid, "claim": original_claim, "new": new_claim}, ...]
          For delete_cids: new is empty string. For revise_cids: new is the best matching revision.
        - final_claims: [{"id": int, "claim": claim_text}, ...]
          Includes keep_cids (original) and revise_cids (revised), reindexed from 1.
          Excludes delete_cids.
    """
    revision_list = []
    final_claims = []

    # Extract lists from classification dictionary
    delete_cids = classification["delete_cids"]
    revise_cids = classification["revise_cids"]
    keep_cids = classification["keep_cids"]

    # Convert to sets for efficient lookup
    delete_cids_set = set(delete_cids)
    revise_cids_set = set(revise_cids)
    keep_cids_set = set(keep_cids)

    # Build a dictionary mapping revise_cids to their best revisions
    revise_best_revisions = {}
    for cid in revise_cids:
        original_claim = claims[cid - 1]["claim"]

        # Collect all non-empty "new" claims from veri_report_list for this claim
        candidate_revisions = []
        for vr in veri_report_list:
            new_claim = vr[cid - 1]["new"]
            if new_claim != "":
                candidate_revisions.append(new_claim)

        # Find the candidate with highest Jaccard similarity to original claim
        if candidate_revisions:
            best_revision = max(
                candidate_revisions,
                key=lambda rev: jaccard_similarity(original_claim, rev)
            )
        else:
            # No revisions available, use original claim
            best_revision = original_claim

        revise_best_revisions[cid] = best_revision

    # Process delete_cids - add to revision_list with empty "new"
    for cid in delete_cids:
        original_claim = claims[cid - 1]["claim"]
        revision_list.append({
            "id": cid,
            "old": original_claim,
            "new": ""
        })

    # Process revise_cids - add to revision_list with best revision
    for cid in revise_cids:
        original_claim = claims[cid - 1]["claim"]
        best_revision = revise_best_revisions[cid]
        revision_list.append({
            "id": cid,
            "old": original_claim,
            "new": best_revision
        })

    # Build final_claims in original claim order (maintaining order, excluding deletes)
    current_id = 1
    for cid in range(1, len(claims) + 1):
        if cid in delete_cids_set:
            continue  # Skip deleted claims

        if cid in revise_cids_set:
            # Use the revised claim
            claim_text = revise_best_revisions[cid]
        else:
            # Keep_cids: use original claim
            claim_text = claims[cid - 1]["claim"]

        final_claims.append({
            "id": current_id,
            "claim": claim_text
        })
        current_id += 1

    return revision_list, final_claims


async def apply_revisions_to_summary(
    summary: str,
    revision_list: list,
    client: AsyncOpenAI,
    semaphore: asyncio.Semaphore,
    tracker: GPTUsageTracker,
    tracker_lock: asyncio.Lock,
    model: str = "gpt-5-mini"
) -> str:
    """
    Apply revisions to a summary by deleting and/or modifying claims.

    Args:
        summary: Original summary text
        revision_list: List of revision dicts from generate_revision_list()
            Format: [{"id": int, "old": str, "new": str}, ...]
            Empty "new" means delete, non-empty "new" means replace.
        client: AsyncOpenAI client instance
        semaphore: Semaphore for rate limiting
        tracker: GPT usage tracker
        tracker_lock: Lock for thread-safe tracker updates
        model: GPT model to use

    Returns:
        Edited summary with claims deleted or modified as specified.
        Returns original summary if revision_list is empty.
    """
    if len(revision_list) == 0:
        print("No revisions to apply")
        return summary

    print("Applying revisions to summary...")

    async with semaphore:
        response = await client.responses.create(
            model=model,
            input=[{"role": "system",
                    "content": "You are a concise academic assistant. You edit a given text based on instructions. Use plain English, avoid speculation. Do not add facts or world knowledge."},
                   {"role": "developer",
                    "content": """
    Instructions:
    - Read A TEXT block between <text> and </text>, this is the document to edit.
    - Read A JSON array of revisions between <revisions> and </revisions>: [{"old": "...", "new": ""} or {"old": "...", "new": "..."}, ...]
    - For entries with empty "new": DELETE the old claim from the text
    - For entries with non-empty "new": REPLACE the old claim with the new claim
    - Maintain the fluency and clarity in the writing, bridge gaps with brief transitions if necessary.
    - Only return edited text in plain text. Do not add any comments or section titles.
    - If no revisions are provided, maintain the original text.
                                    """},
                   {"role": "user",
                    "content": [
                        {"type": "input_text",
                         "text": "Apply the specified revisions to the given text."},
                        {"type": "input_text", "text":
                         "<text>\n" + summary + "\n</text>"},
                        {"type": "input_text", "text":
                         "<revisions>\n" + json.dumps(revision_list) + "\n</revisions>"}
                    ]
                    }]
        )

    async with tracker_lock:
        tracker.update(response.usage)

    return response.output_text


async def verify_article_summary(target_summary, passages: pd.core.series.Series, tracker: GPTUsageTracker, prompt_paramters: dict, tracker_lock, semaphore, model="gpt-5-mini"):
    """
    Verify and correct an article summary against source passages.

    This is the main orchestration function that uses the following steps:
    1. Extract claims from summary using extract_claims()
    2. Verify claims against passages using verify_claims_against_passages()
    3. Classify claims and generate revision list using classify_claims() and generate_revision_list()
    4. Apply revisions to summary using apply_revisions_to_summary()

    Args:
        target_summary: Summary text to verify
        passages: Pandas Series of source passage texts
        tracker: GPT usage tracker
        prompt_paramters: Dictionary with client and other parameters
        tracker_lock: Lock for thread-safe tracker updates
        semaphore: Semaphore for rate limiting
        model: GPT model to use

    Returns:
        Tuple of:
        - verified_summary: Corrected summary string after applying revisions
        - final_claims: List of final claims after verification
        - revision_list: List of revisions applied to the summary
        Returns "Verification Failed" if verification process fails.
    """
    client = prompt_paramters["client"]

    # Step 1: Extract claims from summary
    claims = await extract_claims(
        summary=target_summary,
        client=client,
        semaphore=semaphore,
        tracker=tracker,
        tracker_lock=tracker_lock,
        model=model
    )

    if len(claims) == 0:
        print("No claims extracted from summary")
        return target_summary

    # Step 2: Verify claims against all passages
    veri_report_list = await verify_claims_against_passages(
        claims=claims,
        passages=passages,
        client=client,
        semaphore=semaphore,
        tracker=tracker,
        tracker_lock=tracker_lock,
        model=model
    )

    if len(veri_report_list) == 0:
        return "Verification Failed"

    # Step 3: Classify claims and claim reorganize
    classification = classify_claims(claims, veri_report_list)
    revision_list, final_claims = generate_revision_list(
        claims, veri_report_list, classification)

    # Step 5: Revise claims with missing context
    verified_summary = await apply_revisions_to_summary(
        summary=target_summary,
        revision_list=revision_list,
        client=client,
        semaphore=semaphore,
        tracker=tracker,
        tracker_lock=tracker_lock,
        model=model
    )

    return verified_summary, final_claims, revision_list


async def categorize_claims(
    final_claims: list,
    client: AsyncOpenAI,
    semaphore: asyncio.Semaphore,
    tracker: GPTUsageTracker,
    tracker_lock: asyncio.Lock,
    model: str = "gpt-5-mini",
    max_attempts: int = 2
) -> list:
    """
    Categorize each claim as one of: "role", "context", "mechanism", "outcome", "other".

    Args:
        final_claims: List of claim dictionaries with format [{"id": int, "claim": str}, ...]
        client: AsyncOpenAI client instance
        semaphore: Semaphore for rate limiting
        tracker: GPT usage tracker
        tracker_lock: Lock for thread-safe tracker updates
        model: GPT model to use
        max_attempts: Maximum number of retry attempts

    Returns:
        List of categorized claims with format:
        [{"id": int, "claim": str, "category": str}, ...]
        Returns empty list if categorization fails.
    """
    print("Categorizing claims...")
    n_attempts = max_attempts

    while n_attempts > 0:
        n_attempts -= 1
        async with semaphore:
            response = await client.responses.create(
                model=model,
                input=[{"role": "system",
                        "content": "You are a biomedical claim categorizer. You analyze scientific claims and classify them into predefined categories based on their content. Be precise and consistent in your categorizations."},
                       {"role": "developer",
                        "content": """
Instructions:
- Read the JSON format claim list provided by the user.
- Categorize each claim into ONE of the following categories:
  1. "role" - The biological role, function, or identity of the gene (e.g., "Gene X acts as a transcription factor", "Gene X is a key regulator of Z", "Gene W functions as a kinase")
  2. "context" - Experimental or biological context, conditions, or settings, including context-specific role (e.g., "during embryonic development", "in the adult hippocampus", "under hypoxic conditions", "in cancer cells")
  3. "mechanism" - Molecular or cellular mechanisms, interactions, or processes (e.g., "activates Wnt signaling pathway", "interacts with Beta-catenin", "regulates gene expression through chromatin remodeling", "phosphorylates target protein")
  4. "outcome" - Downstream effects, phenotypic consequences, or other observations (e.g., "promotes neuronal differentiation", "leads to apoptosis", "results in increased cell proliferation")
  5. "other" - Claims that don't fit any of the above categories or are primarily methodological, background information, etc.
- Preserve the original claim text and IDs exactly.
- Return the results as a JSON array with the following format:
[
    {
        "id": 1,
        "claim": "original claim text",
        "category": "role"
    },
    {
        "id": 2,
        "claim": "original claim text",
        "category": "mechanism"
    }
]
- Return an empty JSON array [] if no claims are provided or the input is blank.
- Ensure each claim is assigned exactly one category.
                        """},
                       {"role": "user",
                        "content": [
                            {"type": "input_text",
                                "text": "Categorize the following claims:"},
                            {"type": "input_text",
                                "text": json.dumps(final_claims)}
                        ]
                        }]
            )

        categorized_claims = json.loads(response.output_text)

        async with tracker_lock:
            tracker.update(response.usage)

        # Validate output format
        try:
            jsonschema.validate(instance=categorized_claims,
                                schema=CATEGORY_SCHEMA)
        except jsonschema.exceptions.ValidationError:
            continue

        # Check if ids are sequential and match input
        if not has_sequential_ids(categorized_claims):
            continue

        # Check if output length matches input length
        if len(final_claims) != len(categorized_claims):
            continue

        return categorized_claims

    print("Failed to categorize claims after all attempts")
    return []


async def generate_brief_from_claims(
    categorized_claims: list,
    paper_id: str,
    client: AsyncOpenAI,
    semaphore: asyncio.Semaphore,
    tracker: GPTUsageTracker,
    tracker_lock: asyncio.Lock,
    model: str = "gpt-5-mini"
) -> tuple:
    """
    Process categorized claims to extract role claims and generate a brief summary.

    Args:
        categorized_claims: List of claim dictionaries with format [{"id": int, "claim": str, "category": str}, ...]
        paper_id: Identifier for the paper
        client: AsyncOpenAI client instance
        semaphore: Semaphore for rate limiting
        tracker: GPT usage tracker
        tracker_lock: Lock for thread-safe tracker updates
        model: GPT model to use

    Returns:
        Tuple of:
        - role_claims_list: List of {"claim": str, "paper": str} for role claims
        - brief_summary: 1-2 sentence brief from context/mechanism/outcome claims (empty string if none)
    """
    # Step 1: Extract role claims
    role_claims_list = []
    for claim_dict in categorized_claims:
        if claim_dict.get("category") == "role":
            role_claims_list.append({
                "claim": claim_dict.get("claim", ""),
                "paper": str(paper_id)
            })

    # Step 2: Filter synthesis claims (context, mechanism, outcome)
    synthesis_claims = [
        claim_dict for claim_dict in categorized_claims
        if claim_dict.get("category") in ["context", "mechanism", "outcome"]
    ]

    # If no synthesis claims, return empty brief
    if len(synthesis_claims) == 0:
        return role_claims_list, ""

    # Step 3: Generate brief from synthesis claims
    print(f"Generating brief for paper {paper_id}...")

    async with semaphore:
        response = await client.responses.create(
            model=model,
            input=[{"role": "system",
                    "content": "You are a biomedical synthesis writer. You create concise, flowing summaries from categorized scientific claims. Focus on the logical flow and main points rather than exhaustive coverage."},
                   {"role": "developer",
                    "content": """
Instructions:
- Read the provided JSON array of claims, each with a category ("context", "mechanism", or "outcome").
- Synthesize these claims into a brief, coherent summary of 1-2 sentences.
- Follow this logical flow when possible:
  1. Context: biological/experimental setting or conditions
  2. Mechanism: molecular/cellular processes or interactions
  3. Outcome: downstream effects or consequences
- Be selective and recapitulative - capture the main point rather than listing every detail.
- Ignore Assay/protocol detail, long gene lists, Over-precise numbers
- Write in clear, flowing prose without bullet points or section headers.
- Use strong causal verbs only if explicitly supported by the claims.
- If the claims are insufficient to form a coherent narrative, generate a descriptive brief that covers key information.
- Control total word count under 50 words, and the mechanism part can be very concise (1-2 key steps), under 20 words.
- Return ONLY the 1-2 sentence brief as plain text (no JSON, no quotes).
                    """},
                   {"role": "user",
                    "content": [
                        {"type": "input_text",
                            "text": "Generate a brief summary from the following claims:"},
                        {"type": "input_text",
                            "text": json.dumps(synthesis_claims)}
                    ]
                    }]
        )

    async with tracker_lock:
        tracker.update(response.usage)

    brief = response.output_text.strip()

    return role_claims_list, brief


async def generate_brief_from_summary(
    summary: str,
    prompt_paramters: dict,
    tracker: GPTUsageTracker,
    tracker_lock: asyncio.Lock,
    semaphore: asyncio.Semaphore,
    model: str = "gpt-5-mini"
) -> str:
    """
    Generate a brief summary from an article summary about gene role and functions.

    Args:
        summary: Article summary text about gene role and functions
        prompt_paramters: Dictionary with g_insert, ct_insert, and client
        tracker: GPT usage tracker
        tracker_lock: Lock for thread-safe tracker updates
        semaphore: Semaphore for rate limiting
        model: GPT model to use

    Returns:
        Brief summary string (less than 40 words) following role(context) -> mechanism -> outcome flow
        Returns empty string if summary is empty or None
    """
    # Return empty string if summary is empty/None
    if not summary:
        return ""

    gene = prompt_paramters["g_insert"]
    cell_type = prompt_paramters["ct_insert"]
    client = prompt_paramters["client"]

    async with semaphore:
        response = await client.responses.create(
            model=model,
            input=[{"role": "system",
                    "content": "You are a biomedical synthesis writer. You create concise, flowing summaries from scientific texts. Focus on capturing the essential narrative in minimal words."},
                   {"role": "developer",
                    "content": f"""
Instructions:
- Read the provided article summary about {gene} role and functions in {cell_type}.
- Shorten it to a brief summary of less than 40 words.
- Follow this logical flow when supported:
  1. Gene Role (including context): biological role, function, or identity in specific settings
  2. Mechanism: molecular/cellular processes (be very concise, 1-2 key steps, indirect steps are ommittable, under 20 words)
  3. Outcome: downstream effects or consequences
- Be selective and recapitulative - capture the main point rather than listing every detail.
- Ignore Assay/protocol details, long gene lists, Over-precise numbers
- Use strong causal verbs only if explicitly supported by the text.
- Write in clear, flowing prose without bullet points or section headers.
- If the summary is insufficient to form a coherent narrative, generate a descriptive brief that covers key information.
- Return ONLY the brief summary as plain text (no JSON, no quotes).
                    """},
                   {"role": "user",
                    "content": [
                        {"type": "input_text",
                            "text": "Generate a brief summary from the following article summary:"},
                        {"type": "input_text",
                            "text": summary}
                    ]
                    }]
        )

    async with tracker_lock:
        tracker.update(response.usage)

    brief = response.output_text.strip()

    return brief


async def generate_synopsis_from_briefs(
    briefs: list,
    prompt_paramters: dict,
    tracker: GPTUsageTracker,
    tracker_lock: asyncio.Lock,
    semaphore: asyncio.Semaphore,
    model: str = "gpt-5-mini"
) -> str:
    """
    Synthesize multiple briefs into a coherent synopsis with in-text citations.

    Args:
        briefs: List of brief dictionaries with format [{"id": str, "brief": str}, ...]
        prompt_paramters: Dictionary with g_insert, ct_insert, and client
        tracker: GPT usage tracker
        tracker_lock: Lock for thread-safe tracker updates
        semaphore: Semaphore for rate limiting
        model: GPT model to use

    Returns:
        Synopsis paragraph with in-text citations (e.g., [1][2])
        Returns empty string if briefs is empty
    """
    # Return empty string if briefs is empty
    if not briefs:
        return ""

    gene = prompt_paramters["g_insert"]
    cell_type = prompt_paramters["ct_insert"]
    client = prompt_paramters["client"]

    async with semaphore:
        response = await client.responses.create(
            model=model,
            input=[{"role": "system",
                    "content": f"You are a biomedical synthesis writer. You synthesize multiple brief summaries about {gene} in {cell_type} into a coherent synopsis with proper citations. Use the original IDs provided for citations."},
                   {"role": "developer",
                    "content": f"""
Definition of core role:
- A gene’s core role is its most general, context-robust function—the high-level biological job it performs that holds across multiple studies/models.
Instructions:
- Read the provided JSON array of brief summaries. Each has an "id" field (use this exact ID for citations) and "brief" text.
- Structure the synopsis as follows:
  1. CORE ROLES: First, identify and describe the context-agnostic CORE ROLES of {gene} that appear across multiple briefs. Synthesize these into 1-2 sentences. Do not mention contexts or mechanisms.
  2. SPECIFIC CONTEXTS: Then present brief-specific information, grouping by unique roles or contexts when applicable.
- Follow this logical flow within each section: role/context → mechanism → outcome.
- Use in-text citations in square brackets at the end of each sentence:
  - Single citation: [1]
  - Multiple citations supporting same sentence: side-by-side like [1][2][3]
  - Use the EXACT "id" value from the input JSON
- If sources disagree, state conflicting claims in separate sentences with their own citations.
- Use strong causal verbs ONLY if explicitly supported; otherwise use weaker wording.
- Write as flowing prose (no bullet points, no section headers).
- Return ONLY the synopsis paragraph as plain text (no JSON, no quotes).
- If NO valid briefs provided, return an empty string.
                    """},
                   {"role": "user",
                    "content": [
                        {"type": "input_text",
                         "text": f"Synthesize the following briefs about {gene} in {cell_type} into a synopsis with citations:"},
                        {"type": "input_text",
                         "text": json.dumps(briefs)}
                    ]
                    }]
        )

    async with tracker_lock:
        tracker.update(response.usage)

    synopsis = response.output_text.strip()

    return synopsis


async def generate_synopsis(summaries: list, tracker: GPTUsageTracker, prompt_paramters: dict, tracker_lock, semaphore, model="gpt-5-mini"):
    '''
    Generate synopsis based on multiple article summaries and add citations
    input summaries: [{{"id": <pmid>, "summary": <str>, "note": <str>}},...]
    '''
    gene = prompt_paramters["g_insert"]
    cell_type = prompt_paramters["ct_insert"]
    client = prompt_paramters["client"]

    # rebuild index from 1 to n
    summaries = [dict(d) for d in summaries]
    for i, d in enumerate(summaries, start=1):
        d["id"] = i
        del d["note"]

    async with semaphore:
        response = await client.responses.create(
            model=model,
            input=[{"role": "system",
                    "content": f"You are given multiple article summaries about the same topic: the functional relationship between {gene} and {cell_type}. Merge them into ONE coherent synopsis written as a single paragraph (no bullet points). Do not add facts or world knowledge. Use plain English, avoid speculation."},
                   {"role": "developer",
                    "content": f"""
Input:
A JSON format summary list between <JSON> and </JSON>, input template: [{{"id": <int>, "summary": <str>}},...]
Instructions:
- Coverage: include the major points from every summary if it's not blank (merge overlaps; don't drop unique points).
- Priority: list high-level, specific functional statements first (e.g., "key regulator," "specifies," "required for," "drives/maintains identity"). Use strong causal verbs ONLY if explicitly supported; otherwise use weaker wording (e.g., "associated with," "enriched in," "expressed in").
- Keep claims concise, specific, and faithful to the summaries; do not invent details.
- Citations: place supporting ids in square brackets at the end of each sentence, e.g., [1]. If multiple support the same sentence, cite side-by-side like [1][2][3]. Do not cite an id unless it supports that sentence.
- If sources disagree, state the conflicting claims in separate sentences with their own citations.
- Keep the final synopsis shorter than 200 words.
- Output ONLY the synopsis paragraph.
- If NO valid summaries were provided, only respond with an empty string.
                                    """},
                   {"role": "user",
                    "content": [
                        {"type": "input_text",
                         "text": "Merge the provided aritcle summaries into a synopsis paragraph following given instructions."},
                        {"type": "input_text", "text":
                         "<JSON>\n" + json.dumps(summaries) + "\n</JSON>"}
                    ]
                    }]
        )

    async with tracker_lock:
        tracker.update(response.usage)

    return (response.output_text)
