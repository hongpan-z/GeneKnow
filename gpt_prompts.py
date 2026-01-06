from openai import OpenAI
from GeneKnow.text_process import *
import json
import jsonschema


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


def summarize_passage(passage: str, tracker: GPTUsageTracker, prompt_paramters: dict, model="gpt-5-mini"):
    """
    Ask GPT-5 to summarize the facts that involve both gene and cell_type only based on a given passage.
    If no function is revealed, return "no function revealed".
    """
    gene = prompt_paramters["g_insert"]
    cell_type = prompt_paramters["ct_insert"]
    client = prompt_paramters["client"]

    response = client.responses.create(
        model=model,
        input=[{"role": "system",
                "content": "You are a concise academic assistant. You summarize ONLY from the provided context. Do not add facts or world knowledge. Use plain English, avoid speculation."},
               {"role": "developer",
                "content": f"""
Instructions:
- Summarize ONLY claims that explicitly involve BOTH {gene} and {cell_type}, in <100 words.
- Every summary sentence MUST mention BOTH {gene} and {cell_type} (no vague “is expressed” without “in {cell_type}”).
- Prioritize HIGH-LEVEL statements and specific relationship first (e.g., “key regulator,” “specifies,” “required for,” “drives {cell_type} identity/specification”).
- Prefer causal/mechanistic language ONLY when the passage provides evidence (e.g., knockout/knockdown/overexpression, inhibition, rescue, necessity/sufficiency). Use verbs like “specifies,” “is required for,” “drives,” “promotes,” “represses,” “maintains,” “mediates,” or “regulates.”
- If the passage is observational only (expression, correlation, co-localization), use observational language: “{gene} is (specifically) expressed/enriched in {cell_type}” or “correlates with {cell_type} state.”
- Preserve key context and conditions stated in the passage (do not omit), for example: developmental stage (e.g., “during development”), disease/injury state, adult vs embryonic, species, tissue/region, and experimental context.
- Interpret the text literally, and do not add, assume or generalize beyond the passage. (e.g. do not add context or conditions that were not explicitly mentioned in the original text.)
- Output plain text only.
- If methods/figure legend only, or no {gene}-{cell_type} relationship: no function revealed
                """},
               {"role": "user",
                "content": [
                    {"type": "input_text", "text": f"Read the following passage and determine if it describes a function of {gene} in {cell_type}."
                     },
                    {"type": "input_text", "text": passage}
                ]
                }]
    )

    tracker.update(response.usage)
    # print(response.model_dump_json(indent=2))
    return response.output_text


def summarize_article(passage_summaries, tracker: GPTUsageTracker, prompt_paramters: dict, model="gpt-5-mini"):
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

    response = client.responses.create(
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

    tracker.update(response.usage)
    # print(response.model_dump_json(indent=2))
    return response.output_text


def verify_article_summary(target_summary, passages, tracker: GPTUsageTracker, prompt_paramters: dict, model="gpt-5-mini"):
    """
    Verify final summary against original passages.
    GPT can confirm, refine, or reject the summary.
    passages: an Series or List of valid passages
    """
    gene = prompt_paramters["g_insert"]
    cell_type = prompt_paramters["ct_insert"]
    client = prompt_paramters["client"]

    output_schema = {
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

        response = client.responses.create(
            model=model,
            input=[{"role": "system",
                    "content": "You are a claim extractor. Produce atomic, checkable claims that (1) preserve the original meaning, (2) add no external info, (3) avoid redundancy/overlap, and (4) collectively cover the entire source."},
                   {"role": "developer",
                    "content": f"""
Instructions:
- Goal: Extract atomic, checkable claims that exactly reflect the source—no external facts, inference, or speculation.
- Fidelity: Preserve hedging/negation/conditions, entity names/aliases as written, and any numbers, units, directions, or temporal cues.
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

        tracker.update(response.usage)
        structured_claims = json.loads(response.output_text)

        # check the format of output text, try again if failed
        try:
            jsonschema.validate(instance=structured_claims,
                                schema=output_schema)
        except jsonschema.exceptions.ValidationError:
            continue

        success_flag = True

    if success_flag == False:
        print("Failed to extract claims")
        return ("Verification failed")

    # 2. Go through each passage, identify the claims supported by each
    supported_id_dict = dict()  # keys: passage id (position index), value: claim id
    supported_id_set = set()

    for idx, psg in enumerate(passages):
        print("Verifying valid passage " + str(idx+1))

        n_attempts = 2
        success_flag = False

        while n_attempts:
            n_attempts -= 1

            response = client.responses.create(
                model=model,
                input=[{"role": "system",
                        "content": "You are acdemic fact checker. You verify the authenticity and accuracy of claims based on the given evidence passage. Do not add facts or world knowledge that are not mentioned by the evidence passage"},
                       {"role": "developer",
                        "content": f"""
                            Instructions:
                            - Read the evidence passage and go through a list of claims, identify the claims that are supported by the evidence passage.
                            - Avoid making inferences based on anything other than the evidence passage.
                            - Respond with an index list of the supported claims, indices are split by comma, example:
                                '1,2,3,6,7'
                            - If none of the claims are supported, respond with an empty string ''
                                """},
                       {"role": "user",
                        "content": [
                            {"type": "input_text", "text": "Identify the claims supported by the evidence passage"
                             },
                            {"type": "input_text", "text":
                             "Claims: " + "\n".join(claims)},
                            {"type": "input_text", "text":
                             "Evidence passage: " + psg}
                        ]
                        }]
            )

            tracker.update(response.usage)
            supported_ids = response.output_text.split(",")

            # return empty string: no supported claims
            if supported_ids == [''] or supported_ids == ["''"]:
                success_flag = True
                supported_id_dict[idx] = []
                break

            # check the format of output text
            format_check_result = [
                True if re.search("^[0-9]+$", i) else False for i in supported_ids]
            if all(format_check_result) == False:
                continue
            else:
                try:
                    supported_ids = [int(i) for i in supported_ids]
                except ValueError:
                    continue
                success_flag = True
                supported_id_dict[idx] = supported_ids
                for i in supported_ids:
                    supported_id_set.add(i)
                break

        if success_flag == False:
            print(f"Failed verifying claims using passage {str(idx+1)}")
            print(f"Failed verification report: {response.output_text}")

    # 3. Edit summary based on claim report
    print("Final revision")

    claim_id_set = set(claims_dict.keys())
    unsupported_ids = claim_id_set.difference(supported_id_set)

    supported_claims = [claims_dict[key]
                        for key in supported_id_set if key in claims_dict]

    if len(supported_claims) == 0:
        print("No supported claims after verification")
        return ({"claims": [], "verified_summary": "no function revealed"})

    if len(unsupported_ids) == 0:
        print("All the claims are supported by evidence")
        return ({"claims": supported_claims, "verified_summary": target_summary})
    else:
        print("Removing unsupported claims")
        unsupported_claims = ""
        for i in unsupported_ids:
            unsupported_claims += f"- {claims_dict[i]}\n"

    response = client.responses.create(
        model=model,
        input=[{"role": "system",
                "content": "You are a concise academic assistant. You edit a given summary based on instructions. Use plain English, avoid speculation."},
               {"role": "developer",
                "content": f"""
                          Instructions:
                          - Delete specific claims from the summary.
                          - Maintain the fluency and clarity in the writing, bridge gaps with brief transitions if necessary.
                            """},
               {"role": "user",
                "content": [
                        {"type": "input_text",
                            "text": "Edit a given summary to remove specific claims."},
                        {"type": "input_text", "text":
                         "Summary to edit: " + target_summary},
                        {"type": "input_text", "text":
                         "Claims to remove: " + unsupported_claims}
                ]
                }]
    )

    tracker.update(response.usage)

    return ({"claims": supported_claims, "verified_summary": response.output_text})


def generate_synopsis(claim_dict, tracker: GPTUsageTracker, prompt_paramters: dict, model="gpt-5-mini"):
    '''
    Generate synopsis based on multiple article summaries and add citations
    Merge claims, generate synopsis, add citations
    '''

    gene = prompt_paramters["g_insert"]
    cell_type = prompt_paramters["ct_insert"]
    client = prompt_paramters["client"]

    context_string = ""
    for index, key in enumerate(claim_dict):
        claim_list = claim_dict[key]
        claim_list = ["- " + claim for claim in claim_list]

        claim_list_string = f"Claim {index + 1}:\n"
        claim_list_string += "\n".join(claim_list)
        claim_list_string += "\n"

        context_string += claim_list_string

    print(f"Generating synopsis about {gene} in {cell_type}")
    n_attempts = 2
    success_flag = False

    while n_attempts:
        n_attempts -= 1

        response = client.responses.create(
            model=model,
            input=[{"role": "system",
                    "content": "You are a concise academic assistant. You write a single-paragraph synopsis based on instructions. Use plain English, avoid speculation."},
                   {"role": "developer",
                    "content": f"""
                                Instructions:
                                - Merge the claim lists into a non-redundent claim list. Similar claims from different lists are merged into one. Unique claims from different lists are kept as they are.
                                - Compose a synopsis about {gene} function in {cell_type} based on the non-redundent claim list. Keep statements general (mechanisms/pathways/effects at the cell-type level). Ignore claims about fine-grained or conditional details (e.g., specific subtypes of the cell type, assay setups, doses, timepoints, rare contexts).
                                - Synopsis is one paragraph with high readability. No title, no more than 150 words. Bridge gaps with brief transitions if necessary.
                                - Do not add outside knowledge or speculate; rewrite only what is supported by the claims.
                                - Before the period punctuation of each synopsis sentence, cite the ids of the claim lists that support it (example: "TBX21 is a master regulator of T cells [1]."). Use square bracket in-text citation (e.g. [1], [2]). When multiple claim lists are cited, place them side by side (e.g. [1][2][3]). Use only valid indices.
                                - Only output the synopsis. Do not output the non-redundent claim list.
                                """},
                   {"role": "user",
                    "content": [
                        {"type": "input_text",
                            "text": f"Compose a synopsis about {gene} function in {cell_type} based by merging multiple claim lists"},
                        {"type": "input_text", "text":
                         "Claim lists: " + context_string}
                    ]
                    }]
        )

        tracker.update(response.usage)
        synopsis = response.output_text

        # check the format of output text
        citation_indices = re.findall("\\[([0-9]+)\\]", synopsis)
        citation_indices = [int(i) for i in citation_indices]
        # maximum citation number should <= claim_dict len
        if (max(citation_indices) > len(claim_dict)):
            continue
        else:
            success_flag = True
            return (synopsis)

    if success_flag == False:
        print("Synopsis generation failed")
        return ("")
