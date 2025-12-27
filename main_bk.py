from pubmed import *
from gpt_prompts import *
from check_gene_aliases import *
from openai import OpenAI
import csv
import os
import time
os.chdir("C:/projects/AI_project")

# Set the cell type to search
# "interneuron" ["inhibitory neuron"]
# "pyramidal cell" ["pyramidal neuron", "excitatory neuron"]
# "astrocyte" ["astrocytic"]
# "endothelial cell" ["endothelium"]
# "pericyte" ["mural cell", "pericytic"]
# "microglia" []
# "oligodendrocyte" ["oligodendroglia", "oligodendro"]
cell_type = "endothelial cell"
cell_type_aliases = ["endothelium"]

input_file = "query_lists/endothelial_to_check.txt"
output_file = "output/test_out.csv"
usage_log = "output/test_token_usage.csv"

# Read in queried genes
with open(input_file, "r", encoding="utf-8") as f:
    lines = [line.strip() for line in f]

# check gene alias
gene_alias_dict = dict()
for i in lines:
    time.sleep(0.2)  # NCBI API rate limit: 5 request per second
    gene_alias_dict[i] = get_gene_aliases(i)

error_gene = []
no_paper_gene = []
final_results_list = []
token_usage = []

for gene in gene_alias_dict:
    print(gene)
    gene_all_aliases = gene_alias_dict[gene]

    final_results = {"gene": gene, "Summary": "", "PMID": "", "Reference": ""}

    tracker = GPTUsageTracker()  # initiate tracker

    # prepare prompt parameters and search query
    if gene_all_aliases == ['']:
        gene_all_aliases = []
        gene_string = gene
        gene_query = gene
    else:
        gene_string = gene + " (" + "aliases:" + \
            ",".join(gene_all_aliases) + ")"
        gene_query = "(" + gene + " OR " + " OR ".join(gene_all_aliases) + ")"

    if len(cell_type_aliases) == 0:
        ct_string = cell_type
        ct_query = cell_type
    else:
        ct_string = cell_type + \
            " (" + "aliases:" + ",".join(cell_type_aliases) + ")"
        ct_query = "(" + cell_type + " OR " + \
            " OR ".join(cell_type_aliases) + ")"

    # construct prompt parameters
    # Load API key from environment variable
    client1 = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    prompt_paramters = {"gene_string": gene_string,
                        "ct_string": ct_string,
                        "client": client1}

    query_string = gene_query + " AND " + ct_query
    print(query_string)

    try:
        # search for papers
        pubmed_res = search_pubmed(query=query_string, max_results=20)
    except Exception as e:
        print(f"Search error on gene {gene}: {e}")
        error_gene.append(gene)

        final_results["Summary"] = "error earching for papers"
        final_results_list.append(final_results)
        report_dict = tracker.report()
        report_dict["gene"] = gene
        token_usage.append(report_dict)
        continue

    # only keep papers that have pmcid
    pubmed_res = [paper for paper in pubmed_res if paper['pmcid'] != '']

    if len(pubmed_res) == 0:
        no_paper_gene.append(gene)
        final_results["Summary"] = "no paper found"
        final_results_list.append(final_results)
        report_dict = tracker.report()
        report_dict["gene"] = gene
        token_usage.append(report_dict)
        continue

    try:
        # how many full text articles have been retrieved for a given gene
        full_text_retrieved = 0
        max_full_text = 5  # the maximum number of full texts to go through
        function_revealed = False  # Flag that indicates whether function was revealed

        for paper in pubmed_res:
            if full_text_retrieved >= max_full_text:
                print("Already went through " +
                      str(max_full_text) + " full texts")
                break

            xml_text = get_fulltext_from_europepmc(paper['pmcid'])

            if xml_text.startswith("No full text available"):
                print("PMID " + paper["pmid"] + " No full text available")
                continue
            else:
                full_text_retrieved += 1
                print("Full text " + str(full_text_retrieved) +
                      ": PMID " + paper["pmid"])

            # search for target paragraphs
            target_paragraphs = find_entities_in_xml(
                xml_text, [gene] + gene_all_aliases, [cell_type] + cell_type_aliases, max_distance=20)
            if len(target_paragraphs) > 5:  # keep maximum 5 paragraphs
                target_paragraphs = target_paragraphs[0:5]

            # summarize target paragraphs
            paired_results = []  # (summary, paragraph)
            for para in target_paragraphs:
                paired_results.append(
                    (summarize_paragraph(para, tracker, prompt_paramters), para))

            print("\n".join([s for s, p in paired_results]))
            # Filter out the irrelevant ones
            valid_pairs = [(s, p) for s, p in paired_results if s.lower()
                           != "no function revealed"]

            if len(valid_pairs) == 0:
                continue

            final_summary = summarize_all_summaries(
                # a list of valid summaries
                [s for s, p in valid_pairs], tracker, prompt_paramters)

            verification_result = verify_final_summary(
                final_summary, [p for s, p in valid_pairs], tracker, prompt_paramters)

            if "no function revealed" in verification_result.lower():
                final_results["Summary"] = verification_result
                continue
            elif len(verification_result) > 1:
                function_revealed = True
                final_results["Summary"] = verification_result
                final_results["PMID"] = paper['pmid']
                metadata = get_metadata_from_europepmc(paper['pmcid'])
                if metadata != "":
                    bibliography = format_apa_from_europepmc(metadata)
                    final_results["Reference"] = bibliography
                break

        if function_revealed == False:
            final_results["Summary"] = "papers not available or no function revealed"

    except Exception as e:
        print(f"Paper review error on gene {gene}: {e}")
        error_gene.append(gene)
        final_results["Summary"] = "error reviewing papers"
        final_results_list.append(final_results)

    report_dict = tracker.report()
    report_dict["gene"] = gene
    token_usage.append(report_dict)

    final_results_list.append(final_results)


# save results
save_output_to_csv(final_results_list, output_file)
save_usage_to_csv(token_usage, usage_log)

# save error genes
base, ext = os.path.splitext(input_file)
new_filename = f"{base}_error{ext}"
with open(new_filename, "w", encoding="utf-8") as f:
    for line in error_gene:
        f.write(line + "\n")
