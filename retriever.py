# To do
# 1. use Stemmer
# 2. tokenize a fixed phrase (identify cell types)
# 3. decide what bm25 variant to use
# 4. how to get a comprehensive score for both gene and cell type

import bm25s
from bm25s.tokenization import Tokenizer
import Stemmer
import re
import numpy as np
import pandas as pd
from pubmed import *
from text_process import *
from check_gene_aliases import *


# Tokenize the corpus and only keep the ids (faster and saves memory)

# Add a shingle filter(bi-grams/tri-grams) so the index contains a token like t cell.
# Then query that token BM25 treats it as one term, giving strong discrimination.
# Keep unigrams too for recall, but give the shingle field higher boost(as shown above with text.shingles).
# Pick your favorite stemmer, and pass

def custom_splitter(x, keyword_list_1: list, keyword_list_2: list, k2_suffix_allowed=True):
    x = x.lower()
    keyword_list_1 = [item.lower() for item in keyword_list_1]
    keyword_list_2 = [item.lower() for item in keyword_list_2]

    # sort by word len from long to short to avoid partial match
    keyword_list_1.sort(key=len, reverse=True)
    keyword_list_2.sort(key=len, reverse=True)

    # allow letters after cell names, e.g. tregs
    # allow hypens before or after cell names, e.g. treg-specific, car-t-cell
    if k2_suffix_allowed == True:
        for kw in keyword_list_2:
            x = re.sub(
                f'(?u)\\b{kw}\\w*\\b', "__celltype_token__", x)
    else:
        for kw in keyword_list_2:
            x = re.sub(
                f'(?u)\\b{kw}\\b', "__celltype_token__", x)

    # strict match gene names
    for kw in keyword_list_1:
        x = re.sub(
            f'(?u)\\b{kw}\\b', "__gene_token__", x)

    pattern = '(?u)\\b\\w\\w+\\b'
    split_string = re.findall(pattern, x)

    return (split_string)


# Create a tokenizer based on query
def create_tokenizer(gene_aliases: list, celltype_aliases: list, stemmer_use, celltype_suffix_allowed=True):
    def splitter(txt):  # wrapper
        return custom_splitter(txt, keyword_list_1=gene_aliases, keyword_list_2=celltype_aliases, k2_suffix_allowed=celltype_suffix_allowed)

    # Create a tokenizer
    tokenizer = Tokenizer(
        stemmer=stemmer_use,
        splitter=splitter
    )

    return tokenizer


# evaluate relevance score for each paragraph
def get_joint_scores(corpus: list, gene_names: list, celltype_names: list, celltype_suffix_allowed=True):
    stemmer = Stemmer.Stemmer("english")

    # unstem cell type names when celltype_suffix is allowed
    if celltype_suffix_allowed == True:
        celltype_names = stemmer.stemWords(celltype_names)
    # add all "-" connected forms of cell type
    celltype_names.extend([re.sub("\\s+", "-", ct)
                           for ct in celltype_names])
    celltype_names = list(set(celltype_names))

    # create customed tokenizer
    custom_tokenizer = create_tokenizer(
        gene_names, celltype_names, stemmer_use=stemmer, celltype_suffix_allowed=celltype_suffix_allowed)

    # tokenize the corpus
    corpus_tokens = custom_tokenizer.tokenize(
        corpus, return_as="tuple")
    custom_tokenizer.reset_vocab()

    # Create the BM25 model and index the corpus
    retriever = bm25s.BM25()
    retriever.index(corpus_tokens)

    gene_bm25 = retriever.get_scores(["__gene_token__"])

    celltype_bm25 = retriever.get_scores(["__celltype_token__"])

    joint_scores = np.log(1 + gene_bm25 * celltype_bm25)

    return (joint_scores)


def get_evidence_passages(xml_full_text: str, gene_names: list, celltype_names: list, top_n_keep: int, celltype_suffix_allowed=True):
    corpus = extract_paragraphs_from_xml(xml_full_text, upper_limit=500)
    if len(corpus) == 0:
        return None

    joint_scores = get_joint_scores(
        corpus, gene_names, celltype_names, celltype_suffix_allowed=celltype_suffix_allowed)

    passage_df = pd.DataFrame({
        "text": corpus,
        "jr_score": joint_scores
    })

    passage_df = passage_df.sort_values(by="jr_score", ascending=False)
    passage_df = passage_df.reset_index(drop=True)

    # only keep relevant paragraphs
    passage_df_filtered = passage_df[passage_df["jr_score"] > 0]
    if passage_df_filtered.shape[0] == 0:
        return passage_df_filtered
    else:
        n_passages_to_review = min(
            passage_df_filtered.shape[0], top_n_keep)
        passage_df_filtered = passage_df_filtered.iloc[0:n_passages_to_review,]
        return passage_df_filtered


if __name__ == "__main__":
    # PMC11050689
    xml_text = get_fulltext_from_europepmc("PMC7264322")

    corpus = extract_paragraphs_from_xml(xml_text, upper_limit=500)

    gene_names = ["FOXP3"] + get_gene_aliases("FOXP3", "human")
    celltype_names = ["CAF", "CAFs"]

    # # Simple Tester
    corpus = [
        "CAFs are not cafes or cafeteria, it is the plural form of CAF"]

    # custom_splitter(tester, ["FOXP3", "FOXP-3"],
    #                 ["Treg", "regulatory T cell", "regulatory-t-cell", "T-suppressor cell"])

    stemmer = Stemmer.Stemmer("english")

    # unstem cell type query
    celltype_names = stemmer.stemWords(celltype_names)
    # add all "-" connected forms of cell type
    celltype_names.extend([re.sub("\\s+", "-", ct)
                           for ct in celltype_names])
    celltype_names = list(set(celltype_names))

    # create customed tokenizer
    custom_tokenizer = create_tokenizer(
        gene_names, celltype_names, stemmer_use=stemmer, celltype_suffix_allowed=False)

    # tokenize the and corpus
    corpus_tokens = custom_tokenizer.tokenize(
        corpus, return_as="tuple")
    custom_tokenizer.reset_vocab()

    # Create the BM25 model and index the corpus
    retriever = bm25s.BM25()
    retriever.index(corpus_tokens)

    gene_bm25 = retriever.get_scores(["__gene_token__"])

    celltype_bm25 = retriever.get_scores(["__celltype_token__"])

    joint_scores = np.log(1 + gene_bm25 * celltype_bm25)

    passage_df = pd.DataFrame({
        "text": corpus,
        "jr_score": joint_scores
    })

    passage_df = passage_df.sort_values(by="jr_score", ascending=False)

    corpus_tokens[1]["foxp3"]
    corpus_tokens[1]["ipex"]
    # foxp3: 13, ipex: 743
    for i in [38, 29, 9, 4, 13]:
        text_examine = corpus_tokens[0][i]
        occur1 = text_examine.count(13)
        occur2 = text_examine.count(743)
        print(f"foxp3 occurance = {occur1}")
        print(f"ipex occurance = {occur2}")
        print(f"text length = {len(text_examine)}")
        print(f"term frequency = {(occur1 + occur2)/len(text_examine)}")

    gene_bm25[[38, 29, 9, 4, 13]]

    xml_text = get_fulltext_from_europepmc("PMC7264322")

    df = get_evidence_passages(
        xml_text,
        gene_names=["FOXP3"] + get_gene_aliases("FOXP3", "human"),
        celltype_names=["Treg", "T-reg", "Regulatory T cell"],
        top_n_keep=5)
