from openai import OpenAI, AsyncOpenAI
from GeneKnow.text_process import *
import json
import jsonschema
from typing import Any, Iterable, Mapping, Tuple
import asyncio
import pandas as pd


class GPTUsageTracker:
    def __init__(self):
        self.total_queries = 0
        self.total_input_tokens = 0
        self.total_output_tokens = 0

    def update(self, usage):
        self.total_queries += 1
        self.total_input_tokens += usage.input_tokens
        self.total_output_tokens += usage.output_tokens

    def report(self):
        return {
            "total_queries": self.total_queries,
            "input_tokens": self.total_input_tokens,
            "output_tokens": self.total_output_tokens,
            "total_tokens": self.total_input_tokens + self.total_output_tokens
        }


def has_sequential_ids(items: Iterable[Mapping[str, Any]]) -> Tuple[bool, str]:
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
- Summarize ONLY claims that explicitly involve BOTH {gene} and {cell_type}, in <100 words.
- Prioritize HIGH-LEVEL statements and specific relationship first (e.g., “key regulator,” “specifies,” “required for,” “drives {cell_type} identity/specification”).
- Prefer causal/mechanistic language ONLY when the passage provides evidence (e.g., knockout/knockdown/overexpression, inhibition, rescue, necessity/sufficiency). Use verbs like “specifies,” “is required for,” “drives,” “promotes,” “represses,” “maintains,” “mediates,” or “regulates.”
- If the passage is observational only (expression, correlation, co-localization), use observational language: “{gene} is (specifically) expressed/enriched in {cell_type}” or “correlates with {cell_type} state.”
- Preserve key context and conditions stated in the passage (do not omit), for example: developmental stage (e.g., “during development”), disease/injury state, adult vs embryonic, species, tissue/region, and experimental context.
- Interpret the text literally, and do not add, assume or generalize beyond the passage. (e.g. do not add context or conditions that were not explicitly mentioned in the original text.)
- Output plain text only.
- If methods/figure legend only, or no {gene}-{cell_type} relationship, respond: no function revealed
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
    - Merge provided summaries split by '-' into a single summary (<150 words).
    - Preserve as much original information as possible from the input summaries.
    - Interpret the text literally, and do not add, assume or generalize beyond the passage. (e.g. do not add context or conditions that were not explicitly mentioned in the original text.)
    - Do NOT “fill in” missing details (e.g., species, tissue, timing, direction, methods) unless they are explicitly stated in at least one input summary.
    - Keep explicit conditions and contexts (e.g., “during development,” “after injury,” “in adult,” tissue/region, model/assay) whenever mentioned.
    - if only one summary is provided, return it as orginal.
    - Avoid repetition.
    - Focus only on the claims such as biological function that invovles both {gene} and {cell_type}.
    - Only return the final summary as plain text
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


async def verify_article_summary(target_summary, passages: pd.core.series.Series, tracker: GPTUsageTracker, prompt_paramters: dict, tracker_lock, semaphore, model="gpt-5-mini"):
    gene = prompt_paramters["g_insert"]
    cell_type = prompt_paramters["ct_insert"]
    client = prompt_paramters["client"]

    claim_schema = {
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

    # 1. Extract claims from summary
    print("Extracting claims from summary")
    n_attempts = 2
    success_flag = False
    claims_dict = dict()

    while n_attempts:
        n_attempts -= 1
        async with semaphore:
            response = await client.responses.create(
                model=model,
                input=[{"role": "system",
                        "content": "You are a claim extractor. Produce atomic, checkable claims that (1) preserve the original meaning, (2) add no external info, (3) avoid redundancy/overlap, and (4) collectively cover the entire source."},
                       {"role": "developer",
                        "content": f"""
    Instructions:
    - Goal: Extract atomic, checkable claims that exactly reflect the source—no external facts, inference, or speculation.
    - Fidelity: Preserve hedging/negation/conditions, entity names/aliases as written, and any numbers, units, directions, or temporal cues. Avoid ambiguity regarding the subject being referred to (e.g. In "These genes induce...", the genes are unclear).
    - Coverage: Use the fewest non-overlapping claims needed to fully cover the text; split compound statements; avoid redundancy.
    - Neutral phrasing: State each claim plainly and factually, maintaining the source’s tone and certainty level.
    - Return the extracted claims with sequential ids in a JSON array, example:
    [
        {{
            "id" : 1,
            "claim" : "claim1"
        }},
        {{
            "id" : 2,
            "claim" : "claim2"
        }},
        {{
            "id" : 3,
            "claim" : "claim3"
        }}
    ]
    - Retrun the following blank JSON array, if no claims was extracted or the source text is blank:
    []
                                    """},
                       {"role": "user",
                        "content": [
                            {"type": "input_text", "text": "Extract checkable claims from the following summary"
                             },
                            {"type": "input_text", "text":
                             "Summary to extract: " + target_summary},
                        ]
                        }]
            )

        async with tracker_lock:
            tracker.update(response.usage)
        claims = json.loads(response.output_text)

        # check the format of output text, try again if failed
        try:
            jsonschema.validate(instance=claims,
                                schema=claim_schema)
        except jsonschema.exceptions.ValidationError:
            continue

        # check if the ids are integer and seqeuntial
        if not has_sequential_ids(claims):
            continue

        success_flag = True
        break

    if success_flag == False:
        print("Failed to extract claims")

    # 2. Go through each passage, identify the claims supported by each
    veri_schema = {
        "title": "VeriObject",
        "type": "array",
        "items": {
            "type": "object",
                "required": ["id", "support", "new", "cmt"],
                "additionalProperties": False,
                "properties": {
                    "id": {"type": "integer"},
                    "support": {"type": "string", "enum": ["yes", "no"]},
                    "new": {"type": "string"},
                    "cmt": {"type": "string"}
                }
        }
    }

    async def verify_claims_by_the_passage(passage: str, semaphore):
        print("Verifying valid passage: " + passage[0:30] + "...")
        n_attempts = 2
        success_flag = False

        while n_attempts:
            n_attempts -= 1
            async with semaphore:
                response = await client.responses.create(
                    model=model,
                    input=[{"role": "system",
                            "content": "You are acdemic fact checker. You verify the authenticity and accuracy of claims based on the given evidence passage. Do not add facts or world knowledge that are not mentioned by the evidence passage"},
                           {"role": "developer",
                            "content": f"""
    Instructions:
    - You will receive an evidence passage between <passage> and </passage>
    - You will receive a JSON format claim list between <JSON> and </JSON>
    - Go through the claims, judge whether each claim is supported by the evidence passage or not.
    - If one claim is mostly supported, but lacks necessary conditons (e.g. developmental stage, disease, tissue) or the subject being referred to is unclear (e.g. These genes induce ...); mark it as supported and return a modified claim with necessary words added. 
    - The modification should only be addictive and the modified claim should always contain all the information from the original claim.
    - When a modification is made, leave a concise comment suggesting why this modification is necessary.
    - If one claim is unsupported, or totally supported without any necessay addictive modifications, do not return a modified claim or comment.
    - Avoid making inferences based on anything other than the evidence passage.
    - Return the claim ids, support judgement, modifed claims and comments in a JSON array, 
    template:
    [{{"id": <same>, "support": <yes or no>, "new": <modified claim>, "cmt": <why the modification is necessary>}},...]
    example:
    [
    {{
        "id" : 1,
        "support" : "yes",
        "new": "",
        "cmt": ""
    }},
    {{
        "id" : 2,
        "support" : "no",
        "new": "",
        "cmt": ""
    }},
    {{
        "id" : 3,
        "support" : "yes",
        "new": "Gene A is specifically expressed in cell type B during early development",
        "cmt": "The passage suggests early development stage as a constraint"
    }}
    ]
    - Retrun the following blank JSON array, if no claims was extracted or the source text is blank:
    []
                                    """},
                           {"role": "user",
                            "content": [
                                {"type": "input_text", "text": "Identify the claims supported by the evidence passage"
                                 },
                                {"type": "input_text", "text":
                                 "<JSON>\n" + json.dumps(claims) + "\n</JSON>"},
                                {"type": "input_text", "text":
                                 "<passage>\n" + passage + "\n</passage>"}
                            ]
                            }]
                )

            veri_report = json.loads(response.output_text)
            async with tracker_lock:
                tracker.update(response.usage)

            # check the format of output text, try again if failed
            try:
                jsonschema.validate(instance=veri_report,
                                    schema=veri_schema)
            except jsonschema.exceptions.ValidationError:
                continue
            # check if the ids are integer and seqeuntial
            if not has_sequential_ids(veri_report):
                continue
            # check if report length matches claim length
            if len(claims) != len(veri_report):
                continue

            success_flag = True
            break

        if success_flag == True:
            return veri_report
        else:
            return f"Verification Failed: {response.output_text}"

    veri_report_list = await asyncio.gather(*(verify_claims_by_the_passage(i, semaphore) for i in passages), return_exceptions=True)
    verify_claims_by_the_passage

    if any(isinstance(vr, str) for vr in veri_report_list):
        return "Verification Failed"

    # classify claims
    delete_cids = []
    modify_cids = []
    keep_cids = []

    # cid: claim id, start from 1
    for cid in range(1, len(claims)+1):
        modify_flag = any(vr[cid-1]["cmt"] !=
                          '' for vr in veri_report_list)
        delete_flag = all(vr[cid-1]["support"] ==
                          'no' for vr in veri_report_list)
        if modify_flag:
            modify_cids.append(cid)
        elif delete_flag:
            delete_cids.append(cid)
        else:
            keep_cids.append(cid)

    # # check all the report entries for one claim
    # cid = 4
    # for k in veri_report_dict.keys():
    #     print(veri_report_dict[k][cid])

    # 3. delete unsupported claims
    if len(delete_cids) == len(claims):
        print("No supported claims after verification")
        return ("no function revealed")
    if len(delete_cids) == 0:
        print("No halluciated claims to delete")
        summary_ed1 = target_summary
    else:
        print("Removing unsupported claims...")
        delete_claims = ""
        for i in delete_cids:
            delete_claims += f"- {claims[i-1]['claim']}\n"

        async with semaphore:
            response = await client.responses.create(
                model=model,
                input=[{"role": "system",
                        "content": "You are a concise academic assistant. You edit a given text based on instructions. Use plain English, avoid speculation. Do not add facts or world knowledge."},
                       {"role": "developer",
                        "content": f"""
    Instructions:
    - Delete the listed claims between <claims> and </claims> from the given text between <text> and </text>.
    - Maintain the fluency and clarity in the writing, bridge gaps with brief transitions if necessary.
    - Only return edited text in plain text. Do not add any comments or section titles.
    - If no claims are provided, maintain the orignal text.
                                    """},
                       {"role": "user",
                        "content": [
                            {"type": "input_text",
                             "text": "Edit a given text to remove specific claims."},
                            {"type": "input_text", "text":
                             "<text>\n" + target_summary + "\n</text>"},
                            {"type": "input_text", "text":
                             "<claims>\n" + delete_claims + "\n</claims>"}
                        ]
                        }]
            )

        async with tracker_lock:
            tracker.update(response.usage)
        summary_ed1 = response.output_text

    # 4.modify claims
    if len(modify_cids) == 0:
        print("No modification is needed")
        summary_ed2 = summary_ed1
    else:
        print("Adding missed details to finalize the summary...")
        modify_list = []
        for i in modify_cids:
            old = claims[i-1]["claim"]
            # concatenate all the new claims across different passages together
            new = '\n'.join(vr[i-1]["new"]
                            for vr in veri_report_list if vr[i-1]["new"] != "")
            modify_list.append({"old": old, "new": new})

        async with semaphore:
            response = await client.responses.create(
                model=model,
                input=[{"role": "system",
                        "content": "You are a concise academic assistant. You edit a given text based on instructions. Use plain English, avoid speculation. Do not add facts or world knowledge that are not mentioned by the reference table."},
                       {"role": "developer",
                        "content": f"""
    Instructions:
    - A TEXT block between and <text> and </text>, this is the document to edit.
    - A JSON array of dictionaries in this template: [{{"old": "old claim", "new": "new claims" }}, ...], this is your reference table.
    - For each dictionary entry, find the old claim in the text, replace it with the new claim.
    - In the case that two or more new claims sparated by "\n" mapped to ONE old claim:
        - Merge these new claims into one if it does not cause ambiguity or deviate from the original meaning of each new claim.
        - Keep all the new claims if they are not mergable. (e.g. claims about different tissues/conditions/stages)
    - Maintain the fluency and clarity in the writing, bridge gaps with brief transitions if necessary.
    - Only return edited text in plain text. Do not add any comments or section titles.
    - If no claims are provided, maintain the orignal text.
                                    """},
                       {"role": "user",
                        "content": [
                            {"type": "input_text",
                             "text": "Edit a given text to replace a list of claims with a list of new claims."},
                            {"type": "input_text", "text":
                             "<text>\n" + summary_ed1 + "\n</text>"},
                            {"type": "input_text", "text":
                             "<JSON>\n" + json.dumps(modify_list) + "\n</JSON>"}
                        ]
                        }]
            )

        async with tracker_lock:
            tracker.update(response.usage)
        summary_ed2 = response.output_text

    return (summary_ed2)


async def generate_synopsis(summaries: list, tracker: GPTUsageTracker, prompt_paramters: dict, tracker_lock, semaphore, model="gpt-5-mini"):
    '''
    Generate synopsis based on multiple article summaries and add citations
    input summaries: [{{"id": <pmid>, "summary": <str>}},...]
    '''
    gene = prompt_paramters["g_insert"]
    cell_type = prompt_paramters["ct_insert"]
    client = prompt_paramters["client"]

    # rebuild index from 1 to n
    for i, d in enumerate(summaries, start=1):
        d["id"] = i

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
- Coverage: include the major points from every summary if it's not blank (merge overlaps; don’t drop unique points).
- Priority: list high-level, specific functional statements first (e.g., “key regulator,” “specifies,” “required for,” “drives/maintains identity”). Use strong causal verbs ONLY if explicitly supported; otherwise use weaker wording (e.g., “associated with,” “enriched in,” “expressed in”).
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


# async def generate_synopsis_from_claims(claim_dict, tracker: GPTUsageTracker, prompt_paramters: dict, tracker_lock, semaphore, model="gpt-5-mini"):
#     '''
#     Generate synopsis based on multiple article summaries and add citations
#     Merge claims, generate synopsis, add citations
#     '''

#     gene = prompt_paramters["g_insert"]
#     cell_type = prompt_paramters["ct_insert"]
#     client = prompt_paramters["client"]

#     context_string = ""
#     for index, key in enumerate(claim_dict):
#         claim_list = claim_dict[key]
#         claim_list = ["- " + claim for claim in claim_list]

#         claim_list_string = f"Claim {index + 1}:\n"
#         claim_list_string += "\n".join(claim_list)
#         claim_list_string += "\n"

#         context_string += claim_list_string

#     print(f"Generating synopsis about {gene} in {cell_type}")
#     n_attempts = 2
#     success_flag = False

#     while n_attempts:
#         n_attempts -= 1

#         response = client.responses.create(
#             model=model,
#             input=[{"role": "system",
#                     "content": "You are a concise academic assistant. You write a single-paragraph synopsis based on instructions. Use plain English, avoid speculation."},
#                    {"role": "developer",
#                     "content": f"""
# Instructions:
# - Merge the claim lists into a non-redundent claim list. Similar claims from different lists are merged into one. Unique claims from different lists are kept as they are.
# - Compose a synopsis about {gene} function in {cell_type} based on the non-redundent claim list. Keep statements general (mechanisms/pathways/effects at the cell-type level). Ignore claims about fine-grained or conditional details (e.g., specific subtypes of the cell type, assay setups, doses, timepoints, rare contexts).
# - Synopsis is one paragraph with high readability. No title, no more than 150 words. Bridge gaps with brief transitions if necessary.
# - Do not add outside knowledge or speculate; rewrite only what is supported by the claims.
# - Before the period punctuation of each synopsis sentence, cite the ids of the claim lists that support it (example: "TBX21 is a master regulator of T cells [1]."). Use square bracket in-text citation (e.g. [1], [2]). When multiple claim lists are cited, place them side by side (e.g. [1][2][3]). Use only valid indices.
# - Only output the synopsis. Do not output the non-redundent claim list.
#                                 """},
#                    {"role": "user",
#                     "content": [
#                         {"type": "input_text",
#                             "text": f"Compose a synopsis about {gene} function in {cell_type} based by merging multiple claim lists"},
#                         {"type": "input_text", "text":
#                          "Claim lists: " + context_string}
#                     ]
#                     }]
#         )

#         tracker.update(response.usage)
#         synopsis = response.output_text

#         # check the format of output text
#         citation_indices = re.findall("\\[([0-9]+)\\]", synopsis)
#         citation_indices = [int(i) for i in citation_indices]
#         # maximum citation number should <= claim_dict len
#         if (max(citation_indices) > len(claim_dict)):
#             continue
#         else:
#             success_flag = True
#             break

#     if success_flag == True:
#         return (synopsis)
#     else:
#         print("Synopsis generation failed")
#         return ("")
