from openai import AsyncOpenAI
from geneknow.core.config import CONFIG
from geneknow.llm.tracker import GPTUsageTracker
from geneknow.processing.text import generate_prompt_insert, jaccard_similarity
import json
import jsonschema
from typing import Any, Iterable, Mapping, Tuple
import asyncio
import pandas as pd

CLAIM_SCHEMA = {
    "title": "ClaimsObject",
    "type": "object",
    "required": ["claims"],
    "additionalProperties": False,
    "properties": {
        "claims": {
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
    }
}

VERI_SCHEMA = {
    "title": "VeriObject",
    "type": "object",
    "required": ["reports"],
    "additionalProperties": False,
    "properties": {
        "reports": {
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
    }
}

CATEGORY_SCHEMA = {
    "title": "CategoryObject",
    "type": "object",
    "required": ["claims"],
    "additionalProperties": False,
    "properties": {
        "claims": {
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
    }
}

BRIEF_SCHEMA = {
    "title": "BriefObject",
    "type": "object",
    "required": ["type", "brief"],
    "additionalProperties": False,
    "properties": {
        "type": {"type": "string", "enum": ["logical", "factual"]},
        "brief": {"type": "string"}
    }
}


def _parse_json_response(text: str) -> Any:
    """Parse a JSON value from model output, tolerating Markdown code fences."""
    if not text or not text.strip():
        raise json.JSONDecodeError("Empty response", text or "", 0)

    cleaned = text.strip()
    if cleaned.startswith("```"):
        lines = cleaned.splitlines()
        if lines and lines[0].startswith("```"):
            lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        cleaned = "\n".join(lines).strip()

    try:
        return json.loads(cleaned)
    except json.JSONDecodeError:
        starts = [i for i in (cleaned.find("{"), cleaned.find("[")) if i != -1]
        if not starts:
            raise
        start = min(starts)
        end = max(cleaned.rfind("}"), cleaned.rfind("]"))
        if end <= start:
            raise
        return json.loads(cleaned[start:end + 1])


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


async def summarize_passage(passage: str, tracker: GPTUsageTracker, prompt_paramters: dict, tracker_lock, semaphore, model=CONFIG.DEFAULT_MODEL):
    """
    Ask GPT-5 to summarize the facts that involve both gene and context only based on a given passage.
    If no function is revealed, return "no function revealed".
    """
    gene = prompt_paramters["g_insert"]
    context = prompt_paramters["ct_insert"]
    client = prompt_paramters["client"]

    async with semaphore:
        response = await client.responses.create(
            model=model,
            store=CONFIG.OPENAI_STORE,
            input=[{"role": "system",
                    "content": "You are a concise academic assistant. You summarize ONLY from the provided context. Do not add facts or world knowledge. Use plain English, avoid speculation."},
                   {"role": "developer",
                    "content": f"""
Instructions:
- Write a ≤100-word summary of the relationship between {gene} and {context} using only the provided text.
- Prioritize high-level statements and the most specific role first (e.g., specifies, required for, drives identity).
- First determine the relationship structure in the passage (causal chain, intermediary mechanism, parallel listing, or association), then restate it faithfully without merging steps, strengthening claims, or changing hierarchy. Choose connectors based on structure (not fluency); if unsure, use neutral wording.
- Preserve key context and conditions explicitly stated (e.g., developmental stage, disease/injury state, species, tissue/region, experimental setting). Do not add, assume, or generalize beyond the text.
Content Rules:
- First determine whether the passage is {gene}-centered (systematically elaborates {gene} function in {context}) or non–{gene}-centered (mentions {gene} only peripherally or in independent facts).
• If non–{gene}-centered: summarize only direct statements that explicitly mentions both {gene} and {context}, excluding indirect, background, or contextual information.
• If {gene}-centered: write a summary following a logical flow: role(context) → mechanism → outcome, preserving exact relationship structure and drivers without merging steps.
- Inforamtion to ignore: facts not directly related to {gene}, Assay/protocol details, long gene lists, Over-precise numbers
Output:
- Write in natural prose, NO title, NO subtitles, NO bullet points, No arrows.
- AVOID comma splice, MAX two clear clauses per sentence.
- If the passage is methods/figure legend/references, or no {gene}–{context} relationship is present, output: no function revealed
                    """},
                {"role": "user",
                    "content": [
                        {"type": "input_text", "text": f"Read the following passage and summarize the relationship between {gene} and {context}."
                         },
                        {"type": "input_text", "text": passage}
                    ]
                 }]
        )

    async with tracker_lock:
        tracker.update(response.usage)

    return response.output_text


async def summarize_article(passage_summaries, tracker: GPTUsageTracker, prompt_paramters: dict, tracker_lock, semaphore, model=CONFIG.DEFAULT_MODEL):
    """
    Combine multiple summaries into a final summary.
    If all summaries are 'no function revealed', return 'no function revealed'.
    passages: an Series or List of passage summaries
    """
    gene = prompt_paramters["g_insert"]
    context = prompt_paramters["ct_insert"]
    client = prompt_paramters["client"]

    if len(passage_summaries) == 0:
        return "no function revealed"
    if len(passage_summaries) == 1:
        return passage_summaries.iloc[0]

    async with semaphore:
        response = await client.responses.create(
            model=model,
            store=CONFIG.OPENAI_STORE,
            input=[{"role": "system",
                    "content": "You are a concise academic assistant. You summarize ONLY from the provided context. Do not add facts or world knowledge. Use plain English, avoid speculation."},
                   {"role": "developer",
                    "content": f"""
Instructions:
- Merge summaries split by '-' into a single-paragraph summary, remove redundancy (<150 words).
- Focus on claims involving {gene} and {context},
- Stay faithful to the text: do not add or infer details; keep explicit conditions and contexts when stated (e.g. “stage”, “disease”, “model”). You may reorganize for clarity.
Structure:
- First determine whether any passage is a systematic elaboration of {gene} role (follows a logical flow of role->mechanism->outcome), or all the passages just state {gene}-related facts.
• If systematic: write a summary following a logical flow: role(context) → mechanism → outcome, preserving exact relationship structure and drivers without merging steps.

Content Rules:
- Prioritize Core Biological Claims about {gene} over secondary details.
- Do not merge findings across distinct contexts unless explicitly presented together.
- Inforamtion to ignore: facts not directly related to {gene}, Assay/protocol details, long gene lists, Over-precise numbers
Writing Constraints:
- Use causal verbs only if explicitly supported by the text.
- AVOID comma splice, MAX two clear clauses per sentence.
- Use explicit subjects and avoid ambiguous pronouns or demonstratives such as “these cells”, "this mechanism".
- No title, No subtitles, Return plain text only.
- If the passages only non–{gene}-centered content, output: no function revealed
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
    model: str = CONFIG.DEFAULT_MODEL,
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
                store=CONFIG.OPENAI_STORE,
                text={
                    "format": {
                        "type": "json_schema",
                        "name": "claims",
                        "schema": CLAIM_SCHEMA,
                        "strict": True,
                    }
                },
                input=[{"role": "system",
                        "content": "You are a claim extractor. Extract atomic, checkable claims that (1) preserve the original meaning, (2) add no external info, (3) avoid redundancy/overlap, and (4) collectively cover the entire source."},
                       {"role": "developer",
                        "content": """
A claim is defined as one proposition anchored to a single subject–predicate relationship.
Instructions:
- Extract atomic, checkable claims that exactly reflect the source—no external facts, inference, or speculation.
- Preserve hedging/negation/conditions, entity names/aliases as written, and any numbers, units, directions, or temporal cues.
- Replace all pronouns and demonstratives such as "this population", "these cells" with the full explicit entity name described in the source text.
- Split long or compound sentences into multiple claims.
- Each claim must be self-contained and interpretable in isolation, restate necessary constraints, context, and entity names explicitly
- Use the fewest non-overlapping claims needed to fully cover the text.
- Return the extracted claims with sequential ids in a JSON object with a "claims" array, example:
{
    "claims": [
        {
            "id": 1,
            "claim": "claim1"
        },
        {
            "id": 2,
            "claim": "claim2"
        },
        {
            "id": 3,
            "claim": "claim3"
        }
    ]
}
- Return {"claims": []} if no claims were extracted or the source text is blank.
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

        try:
            parsed = _parse_json_response(response.output_text)
        except json.JSONDecodeError:
            continue

        # Validate output format
        try:
            jsonschema.validate(instance=parsed, schema=CLAIM_SCHEMA)
        except jsonschema.exceptions.ValidationError:
            continue

        claims = parsed["claims"]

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
    model: str = CONFIG.DEFAULT_MODEL,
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
                store=CONFIG.OPENAI_STORE,
                text={
                    "format": {
                        "type": "json_schema",
                        "name": "reports",
                        "schema": VERI_SCHEMA,
                        "strict": True,
                    }
                },
                input=[{"role": "system",
                        "content": "You are acdemic fact checker. You verify the authenticity and accuracy of claims based on the given evidence. Do not add facts or world knowledge that are not mentioned by the evidence"},
                       {"role": "developer",
                        "content": """
Instructions:
- Read the evidence passage between <evidence> and </evidence>
- Read a JSON format claim list between <JSON> and </JSON>
- Evaluate each claim for strict semantic faithfulness to the evidence.
Judging Rules (STRICT):
- A claim is "yes" (supported) ONLY if:
1. All relationships (causal, hierarchical, parallel, associative) match the evidence exactly.
2. The strength of verbs and modality (e.g., involved vs mediates) is preserved.
3. No extra conditions, scope, timing, or context are added.
4. No restructuring of relationships occurs.
- A claim is "partial" if ANY of the following occur:
1. Overstatement: The claim strengthens the evidence wording.
2. Relationship Distortion: The claim changes structure:
    parallel → hierarchical
    listing → causal
    associative → mechanistic
3. Scope/Context Drift: added extra contexts, or lacks necessary contexts
4. Minor Inaccuracy: mostly correct but slightly wrong wording or ambiguous subject reference.
- A claim is "no" if:
1. meaning conflicts with evidence
2. the evidence does not contain any relevant phrases of the claim
- If one claim is unsupported, or completely supported without any necessay revisions, do not return a new claim.
- Avoid making inferences based on anything other than the evidence.
- Return the claim ids, support judgement, and revised claims in a JSON object with a "reports" array,
template:
{"reports": [{"id": <same>, "flag": <yes or no or partial>, "new": <new claim>}, ...]}
example:
{
    "reports": [
        {
            "id": 1,
            "flag": "yes",
            "new": ""
        },
        {
            "id": 2,
            "flag": "no",
            "new": ""
        },
        {
            "id": 3,
            "flag": "partial",
            "new": "Gene A is specifically expressed in cell type B during early development"
        }
    ]
}
- Return {"reports": []} if no claims were provided or the source text is blank.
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

        try:
            parsed = _parse_json_response(response.output_text)
        except json.JSONDecodeError:
            continue

        async with tracker_lock:
            tracker.update(response.usage)

        # Validate output format
        try:
            jsonschema.validate(instance=parsed, schema=VERI_SCHEMA)
        except jsonschema.exceptions.ValidationError:
            continue

        veri_report = parsed["reports"]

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
    model: str = CONFIG.DEFAULT_MODEL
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
    model: str = CONFIG.DEFAULT_MODEL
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
        return summary

    async with semaphore:
        response = await client.responses.create(
            model=model,
            store=CONFIG.OPENAI_STORE,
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


async def verify_article_summary(target_summary, passages: pd.core.series.Series, tracker: GPTUsageTracker, prompt_paramters: dict, tracker_lock, semaphore, model=CONFIG.DEFAULT_MODEL, verbose=False):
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
        if verbose:
            print("No claims extracted from summary")
        return target_summary

    if verbose:
        print(f"Extracted {len(claims)} claims from summary")
        for claim in claims:
            print(f"  Claim {claim['id']}: {claim['claim']}")
        print()  # Blank line separator

    # Step 2: Verify claims against all passages
    if verbose:
        print(f"Verifying claims against {len(passages)} passages...")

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

    if verbose:
        print(
            f"Claims to keep: {len(classification['keep_cids'])} (IDs: {classification['keep_cids']})")
        print(
            f"Claims to revise: {len(classification['revise_cids'])} (IDs: {classification['revise_cids']})")
        print(
            f"Claims to delete: {len(classification['delete_cids'])} (IDs: {classification['delete_cids']})")
        print(f"Generated {len(revision_list)} revisions")
        print(f"Final claims after reindex: {len(final_claims)}")
        print("Revisions to apply:")
        for revision in revision_list:
            new_text = revision['new'] if revision['new'] else ""
            print(
                f"  Claim {revision['id']}: \"{revision['old']}\" → \"{new_text}\"")
        print()  # Blank line separator

    # Step 5: Revise claims with missing context
    if verbose:
        print("Applying revisions to summary...")

    verified_summary = await apply_revisions_to_summary(
        summary=target_summary,
        revision_list=revision_list,
        client=client,
        semaphore=semaphore,
        tracker=tracker,
        tracker_lock=tracker_lock,
        model=model
    )

    if len(revision_list) == 0:
        print("No revisions to apply")
    else:
        print(f"{len(revision_list)} revision(s) were applied")

    if verbose:
        print("Verified summary:")
        print(verified_summary)
        print("Summary verification complete")

    return verified_summary, final_claims, revision_list


async def categorize_claims(
    final_claims: list,
    client: AsyncOpenAI,
    semaphore: asyncio.Semaphore,
    tracker: GPTUsageTracker,
    tracker_lock: asyncio.Lock,
    model: str = CONFIG.DEFAULT_MODEL,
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
                store=CONFIG.OPENAI_STORE,
                text={
                    "format": {
                        "type": "json_schema",
                        "name": "categories",
                        "schema": CATEGORY_SCHEMA,
                        "strict": True,
                    }
                },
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
- Return the results as a JSON object with a "claims" array using the following format:
{
    "claims": [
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
}
- Return {"claims": []} if no claims are provided or the input is blank.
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

        try:
            parsed = _parse_json_response(response.output_text)
        except json.JSONDecodeError:
            continue

        async with tracker_lock:
            tracker.update(response.usage)

        # Validate output format
        try:
            jsonschema.validate(instance=parsed, schema=CATEGORY_SCHEMA)
        except jsonschema.exceptions.ValidationError:
            continue

        categorized_claims = parsed["claims"]

        # Check if ids are sequential and match input
        if not has_sequential_ids(categorized_claims):
            continue

        # Check if output length matches input length
        if len(final_claims) != len(categorized_claims):
            continue

        return categorized_claims

    print("Failed to categorize claims after all attempts")
    return []


async def generate_brief_from_summary(
    summary: str,
    prompt_paramters: dict,
    tracker: GPTUsageTracker,
    tracker_lock: asyncio.Lock,
    semaphore: asyncio.Semaphore,
    model: str = CONFIG.DEFAULT_MODEL,
    max_attempts: int = 2
) -> dict:
    """
    Generate a structured brief summary from an article summary about gene role and functions.

    Args:
        summary: Article summary text about gene role and functions
        prompt_paramters: Dictionary with g_insert, ct_insert, and client
        tracker: GPT usage tracker
        tracker_lock: Lock for thread-safe tracker updates
        semaphore: Semaphore for rate limiting
        model: GPT model to use
        max_attempts: Maximum number of retry attempts

    Returns:
        Dictionary with format {"type": "logical"|"factual", "brief": "<40-word brief>"}
        Returns empty dict if summary is empty or None
    """
    # Return empty dict if summary is empty/None
    if not summary:
        return {}

    gene = prompt_paramters["g_insert"]
    context = prompt_paramters["ct_insert"]
    client = prompt_paramters["client"]

    n_attempts = max_attempts

    while n_attempts > 0:
        n_attempts -= 1
        async with semaphore:
            response = await client.responses.create(
                model=model,
                store=CONFIG.OPENAI_STORE,
                text={
                    "format": {
                        "type": "json_schema",
                        "name": "brief",
                        "schema": BRIEF_SCHEMA,
                        "strict": True,
                    }
                },
                input=[{"role": "system",
                        "content": "You are a biomedical synthesis writer. You create concise, flowing summaries from scientific texts. Focus on capturing the essential narrative in minimal words."},
                       {"role": "developer",
                        "content": f"""
Instructions:
- Read the provided article summary.
- Determine structure type: whether the summary follows a {gene}-centered logical flow of role(context) → mechanism → outcome (logical), or only present discrete facts without logical connections (factual).
- Rephrase into one paragraph of clear brief summary under 40 words based on the structure type:
    - If logical type: preserve the role(context) → mechanism → outcome writing structure.
    - If factual type: summarize only direct statements that explicitly mention both {gene} and {context}, excluding indirect, background, or contextual information.
Content Rules:
- Avoid over-compression, focus on the cole biological claims about {gene}
- Include at most 1-2 directly involved mechnasims
- Exclude secondary mechanisms, secondary outcomes, Assay/protocol details, long gene lists, Over-precise numbers
- Claims across distinct contexts or conditions must be expressed as separate statements.
Faithfulness to original relationship
- First determine the relationship structure expressed in the passage (causal chain, intermediary mechanism, parallel listing, or association)
- Restate the structure faithfully without collapsing steps, changing hierarchy or adding links
- choose connectors strictly based on structure, not fluency.
- Ensure predicates expressing relationships remain unchanged (e.g. specify, regulate, upregulate, mediate, coactivate)
Causality control
- Do not introduce causal relationship unless they are directly supported by the input.
- Use causality-implying words cautiously, including  (e.g. "underlie", "drive", "induce", "to", "through", "by") 
Writing Constraints:
- Write in natural prose, NO title, NO subtitles, NO bullet points, No arrows.
- AVOID comma splice, MAX two clear clauses per sentence.
- Ensure every sentence is self-contained and unambiguous, without parentheses or supplemental information.
- Use explicit subjects and avoid ambiguous pronouns or demonstratives such as "these cells", "this mechanism".
Output Format:
Return a JSON object with two keys:
- "type": "logical"/"factual"
- "brief": the brief summary text
Example:
{{"type": "logical", "brief": "Gene X acts as a transcription factor that activates pathway Y, leading to cell differentiation."}}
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

        try:
            brief_obj = _parse_json_response(response.output_text)
            jsonschema.validate(instance=brief_obj, schema=BRIEF_SCHEMA)
            return brief_obj
        except (json.JSONDecodeError, jsonschema.exceptions.ValidationError):
            if n_attempts == 0:
                print("Failed to generate valid structured brief after all attempts")
                return {}
            continue

    return {}


async def generate_synopsis_from_briefs(
    briefs: list,
    prompt_paramters: dict,
    tracker: GPTUsageTracker,
    tracker_lock: asyncio.Lock,
    semaphore: asyncio.Semaphore,
    model: str = CONFIG.DEFAULT_MODEL
) -> str:
    """
    Synthesize multiple briefs into a coherent synopsis with in-text citations.

    Args:
        briefs: List of brief dictionaries with format [{"id": str, "type": str, "brief": str}, ...]
                where type is "logical" or "factual"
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
    context = prompt_paramters["ct_insert"]
    client = prompt_paramters["client"]

    async with semaphore:
        response = await client.responses.create(
            model=model,
            store=CONFIG.OPENAI_STORE,
            input=[{"role": "system",
                    "content": f"You are a biomedical synthesis writer. You synthesize multiple brief summaries about {gene} in {context} into a coherent synopsis paragraph with proper citations. Use the original IDs provided for citations."},
                   {"role": "developer",
                    "content": f"""
Definition of core role:
- The most general, context-robust function {gene} plays — the high-level biological job it performs across multiple studies, especially in the context of {context}.
Input Format:
- Each brief has: "id" (for citations), "type" ("logical" or "factual"), and "brief" (the summary text)
Instructions:
- Read the provided JSON array of brief summaries about the relationship between {gene} and {context}. Brief summaries that do not mention {gene}-{context} relationship should be skipped.
Step1: State Core Roles
    - Identify core roles of {gene} appearing in two or more briefs.
    - Exclude mechanisms, conditions, or outcomes in this section.
    - Do NOT merge distinct roles into a single statement.
    - Skip if no core role was found
Step2: Present Context-specific Narratives
    - Prioritize "logical" type briefs and include "factual" briefs after them, 
    - Present brief-specific narratives or facts about {gene}, one at a time without merging across briefs.
    - Do not skip or simplify any logical steps in the original briefs, unless already mentioned as core roles.
    - Preserve relationship types exactly (causal, mechanistic, parallel, associative), Do NOT strengthen verbs or restructure relationships.
    - Do NOT combine mechanisms or outcomes across different briefs unless explicitly shared.
Step3: Add minimal transition words to improve flow, but do NOT change meaning, relationships, emphasis, or introduce new information.
Citation Rules:
- Use in-text citations at sentence end (before period): single [1]; multiple [1][2][3].
- Use the EXACT "id" from the input JSON.
- If sources disagree, present conflicting claims in separate sentences.
Writing Constraints:
- AVOID comma splice, MAX two clear clauses per sentence.
- Use explicit subjects and avoid ambiguous pronouns or demonstratives such as "these cells", "this mechanism".
- Write a paragraph in natural prose, NO title, NO subtitles, NO bullet points, No arrows.
- Output plain text only.
- If NO valid briefs provided, return an empty string.
                    """},
                   {"role": "user",
                    "content": [
                        {"type": "input_text",
                         "text": f"Synthesize the following briefs about {gene} in {context} into a synopsis with citations:"},
                        {"type": "input_text",
                         "text": json.dumps(briefs)}
                    ]
                    }]
        )

    async with tracker_lock:
        tracker.update(response.usage)

    synopsis = response.output_text.strip()
    synopsis = synopsis.replace("\n", " ")

    return synopsis


async def generate_synopsis(summaries: list, tracker: GPTUsageTracker, prompt_paramters: dict, tracker_lock, semaphore, model=CONFIG.DEFAULT_MODEL):
    '''
    Generate synopsis based on multiple article summaries and add citations
    input summaries: [{{"id": <pmid>, "summary": <str>, "note": <str>}},...]
    '''
    gene = prompt_paramters["g_insert"]
    context = prompt_paramters["ct_insert"]
    client = prompt_paramters["client"]

    # rebuild index from 1 to n
    summaries = [dict(d) for d in summaries]
    for i, d in enumerate(summaries, start=1):
        d["id"] = i
        del d["note"]

    async with semaphore:
        response = await client.responses.create(
            model=model,
            store=CONFIG.OPENAI_STORE,
            input=[{"role": "system",
                    "content": f"You are given multiple article summaries about the same topic: the functional relationship between {gene} and {context}. Merge them into ONE coherent synopsis written as a single paragraph (no bullet points). Do not add facts or world knowledge. Use plain English, avoid speculation."},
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
