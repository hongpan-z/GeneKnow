from openai import OpenAI
from GeneKnow.gpt_prompts import GPTUsageTracker


def summarize_full_article(full_text, tracker: GPTUsageTracker, prompt_paramters: dict, model="gpt-5-mini"):
    """
    Combine multiple summaries into a final concise summary.
    If all summaries are 'no function revealed', return 'no function revealed'.
    passages: an Series or List of passage summaries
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
- Read the full text article between <full text> and </full text> tag
- Summarize ONLY claims that explicitly involve BOTH {gene} and {cell_type}, in <150 words.
- Prioritize HIGH-LEVEL statements and specific relationship first (e.g., “key regulator,” “specifies,” “required for,” “drives {cell_type} identity/specification”).
- Prefer causal/mechanistic language ONLY when the passage provides evidence (e.g., knockout/knockdown/overexpression, inhibition, rescue, necessity/sufficiency). Use verbs like “specifies,” “is required for,” “drives,” “promotes,” “represses,” “maintains,” “mediates,” or “regulates.”
- If the passage is observational only (expression, correlation, co-localization), explicitly label it as non-causal using wording like “is expressed in,” “is enriched in,” or “correlates with” (avoid “associated”).
- Preserve key context and conditions stated in the passage (do not omit): developmental stage (e.g., “during development”), disease/injury state, adult vs embryonic, species, tissue/region, and experimental context.
- Interpret the text literally, and do not add, assume or generalize beyond the passage. (e.g. do not add context or conditions that were not explicitly mentioned in the original text.)
- Output plain text only.
- If methods/figure legend only, or no {gene}-{cell_type} relationship, respond: no function revealed
                """},
               {"role": "user",
                "content": [
                    {"type": "input_text", "text": f"Read the following passage and determine if it describes a function of {gene} in {cell_type}."
                     },
                    {"type": "input_text", "text":
                        "<full text>\n" + full_text + "\n</full text>\n"}
                ]
                }]
    )

    tracker.update(response.usage)
    # print(response.model_dump_json(indent=2))
    return response.output_text
