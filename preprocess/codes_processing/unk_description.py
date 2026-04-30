"""
    Yield descriptions for all unknown concept IDs (concepts that appear in
    the ukb/su vocabs but are missing from the existing description index).

    - Merges 4 domains (Condition, Drug, Measurement, Procedure) into a
      single table, then splits into NUM_CHUNKS chunks processed in parallel.
    - For Measurement concepts, decile variants (_0 ... _9) are added so
      each decile receives its own description.

    Output:
        /remote/home/jmkim96/data/medrep/unk_descriptions/chunks/chunk_{i}.csv
        /remote/home/jmkim96/data/medrep/unk_descriptions/unk_descriptions.csv
        /remote/home/jmkim96/data/medrep/unk_concept_idx.csv
"""

import os
import argparse
import pandas as pd
import numpy as np
import openai
from tqdm import tqdm
import time
import sys
import traceback
import multiprocessing as mp
import torch


openai.api_key = ""

PromptFor = {
    'Condition': '### Instruction: Briefly explain the clinical background and regarding treatments of each concept name (condition) with less than 5 sentences. Do not include sentences that are too ordinary (such as "further details would depend on the specific situation) and focus on describing the representative clinical features of the concept.',
    'Drug': '### Instruction: Briefly explain the clinical background and purpose of each concept name (drug) with less than 5 sentences. Do not include sentences that are too ordinary (such as "further details would depend on the specific situation) and focus on describing the representative clinical features of the concept. For explanation, if it exists in the concept name, take into account the detailed items of the concept such as ingredient, dosage form, and strength. If several drugs are contained in a concept, do not explain those drugs separately, but explain the concept name comprehensively and finish the answer with less than 5 sentences.',
    'Measurement': '### Instruction: Briefly explain the clinical background and context of each concept name (measurement) with less than 5 sentences. Do not include sentences that are too ordinary (such as "further details would depend on the specific situation) and focus on describing the representative clinical features of the concept. For explanation, if it exists in the concept name, describe what the decile means clinically.',
    'Procedure': '### Instruction: Briefly explain the clinical background and purpose of each concept name (procedure) with less than 5 sentences. Do not include sentences that are too ordinary (such as "further details would depend on the specific situation) and focus on describing the representative clinical features of the concept.',
}

NUM_CHUNKS = 32
CATEGORIES = ['Condition', 'Drug', 'Measurement', 'Procedure']

SPATH = '/remote/home/jmkim96/data/medrep/unk_descriptions'
CHUNK_DIR = os.path.join(SPATH, 'chunks')
FINAL_PATH = os.path.join(SPATH, 'unk_descriptions.csv')
UNK_IDX_PATH = '/remote/home/jmkim96/data/medrep/unk_concept_idx.csv'


def build_target_table():
    """Build the full table of unknown concepts (all domains merged)."""
    special_tokens = ['[PAD]', '[MASK]', '[UNK]', '[CLS]', '[SEP]', 'M', 'F']
    vocab_ukb = list(torch.load("/remote/home/jmkim96/projects/eofusion/usedata/ukb/vocab.pt").keys())
    vocab_su = list(torch.load("/remote/home/jmkim96/projects/eofusion/usedata/su/vocab.pt").keys())
    vocab = vocab_ukb + vocab_su
    vocab = [i for i in vocab if i not in special_tokens and 'race' not in i]
    vocab = pd.DataFrame(list(set(vocab)), columns=['concept_id'])

    exist_ids = pd.read_csv('/remote/home/jmkim96/data/medrep/concept_idx.csv')['concept_id'].astype(str).values
    unk_ids = vocab[~vocab['concept_id'].isin(exist_ids)]['concept_id'].values
    unk_cids = list(set([int(u.split('_')[0]) for u in unk_ids]))

    co = pd.read_csv('/remote/home/jmkim96/data/concept/CONCEPT.csv', delimiter='\t').set_index('concept_id')
    co_unk = co.loc[unk_cids].reset_index()
    co_unk = co_unk[co_unk['domain_id'].isin(CATEGORIES)].copy()

    # For Measurement concepts, include base + decile variants (_0 ... _9).
    meas = co_unk[co_unk['domain_id'] == 'Measurement'].copy()
    meas_with_deciles = []
    for n, i in enumerate(['1st', '2nd', '3rd'] + [f'{j}th' for j in range(4, 11)]):
        meas_tmp = meas.copy()
        meas_tmp['concept_name'] = meas_tmp['concept_name'].apply(lambda x: f"{x} ({i} decile)")
        meas_tmp['concept_id'] = meas_tmp['concept_id'].apply(lambda x: f"{x}_{n}")
        meas_with_deciles.append(meas_tmp)

    non_meas = co_unk[co_unk['domain_id'] != 'Measurement'].copy()
    full = pd.concat([non_meas, meas] + meas_with_deciles, ignore_index=True)
    full['concept_id'] = full['concept_id'].astype(str)
    full = full[['concept_id', 'concept_name', 'domain_id']].reset_index(drop=True)
    return full


def extract_issues_with_retry(base_prompt, concept_name, tag, retries=30):
    flag = True
    use_prompt = base_prompt + '\n' + f"### Concept name: {concept_name} \n"
    for attempt in range(retries):
        try:
            response = openai.chat.completions.create(
                model="gpt-4o-mini",
                messages=[
                    {"role": "system", "content": "You are a helpful assistant."},
                    {"role": "user", "content": use_prompt},
                ]
            )
            return flag, response.choices[0].message.content
        except openai.RateLimitError:
            print(f"[{tag}] Rate limit: attempt {attempt + 1}, waiting 20s...", flush=True)
            time.sleep(20)
        except KeyboardInterrupt:
            print(f'[{tag}] KeyboardInterrupt', flush=True)
            sys.exit(1)
        except Exception as e:
            print(f'[{tag}] Error: {e}', flush=True)
            traceback.print_exc()
            flag = False
            return flag, None

    flag = False
    return flag, "Rate limit exceeded"


def process_chunk(task):
    chunk_idx, chunk_df = task
    out_path = os.path.join(CHUNK_DIR, f'chunk_{chunk_idx}.csv')

    if os.path.exists(out_path):
        existing = pd.read_csv(out_path)
        start_idx = existing.shape[0]
        responses = list(existing['concept_description'])
    else:
        start_idx = 0
        responses = []

    total = chunk_df.shape[0]
    print(f"[chunk {chunk_idx}] start: total={total}, resume_from={start_idx}", flush=True)

    count = 1
    iterator = chunk_df.iloc[start_idx:].itertuples(index=False)
    for row in tqdm(iterator, total=total - start_idx,
                    desc=f"chunk {chunk_idx}", position=chunk_idx, leave=False):
        base_prompt = PromptFor[row.domain_id]
        tag = f"chunk {chunk_idx} / {count}"
        flag, response = extract_issues_with_retry(base_prompt, row.concept_name, tag)

        if response == "Rate limit exceeded":
            tmp = chunk_df.iloc[:start_idx + len(responses)].copy()
            tmp['concept_description'] = responses
            tmp.to_csv(out_path, index=None)
            sys.exit(f"[chunk {chunk_idx}] terminated by rate limit")

        if flag is False or count % 500 == 0:
            tmp = chunk_df.iloc[:start_idx + len(responses)].copy()
            tmp['concept_description'] = responses
            tmp.to_csv(out_path, index=None)
            if flag is False:
                sys.exit(f"[chunk {chunk_idx}] error occurred, temp saved")

        responses.append(response)
        count += 1

    out = chunk_df.copy()
    out['concept_description'] = responses
    out.to_csv(out_path, index=None)
    print(f"[chunk {chunk_idx}] done ({len(responses)} rows)", flush=True)
    return chunk_idx


def merge_chunks(num_chunks):
    frames = []
    for i in range(num_chunks):
        p = os.path.join(CHUNK_DIR, f'chunk_{i}.csv')
        if not os.path.exists(p):
            print(f"Missing chunk file: {p}", flush=True)
            continue
        frames.append(pd.read_csv(p))
    merged = pd.concat(frames, ignore_index=True)
    merged['concept_id'] = merged['concept_id'].astype(str)
    # Deduplicate on concept_id (keep first occurrence).
    merged['row'] = merged.groupby('concept_id').cumcount() + 1
    merged = merged[merged['row'] == 1].drop(columns=['row'])
    merged.to_csv(FINAL_PATH, index=None)
    print(f"Saved merged file: {FINAL_PATH} ({merged.shape[0]} rows)", flush=True)


def build_unk_concept_idx():
    """Write unk_concept_idx.csv (concept_id column only, same order as unk_descriptions.csv)."""
    df = pd.read_csv(FINAL_PATH)
    os.makedirs(os.path.dirname(UNK_IDX_PATH), exist_ok=True)
    df[['concept_id']].to_csv(UNK_IDX_PATH, index=None)
    print(f"Saved concept index: {UNK_IDX_PATH} ({df.shape[0]} rows)", flush=True)


def run_test(n):
    """Sample n concepts (stratified by domain if possible) and print results."""
    full = build_target_table()
    print(f"Total unknown concepts (with decile variants): {full.shape[0]}", flush=True)

    sampled = []
    per_domain = max(1, n // len(CATEGORIES))
    for c in CATEGORIES:
        sub = full[full['domain_id'] == c]
        if sub.shape[0] == 0:
            continue
        sampled.append(sub.sample(n=min(per_domain, sub.shape[0]), random_state=0))
    sample = pd.concat(sampled, ignore_index=True).head(n)
    print(f"\n--- Sampled {sample.shape[0]} concepts for test ---\n", flush=True)
    print(sample[['concept_id', 'concept_name', 'domain_id']].to_string(index=False), flush=True)

    print("\n--- Generating descriptions (serial) ---\n", flush=True)
    results = []
    for i, row in enumerate(sample.itertuples(index=False), start=1):
        flag, response = extract_issues_with_retry(
            PromptFor[row.domain_id], row.concept_name, tag=f"test {i}")
        print(f"\n[{i}] {row.concept_id} | {row.domain_id} | {row.concept_name}")
        print(f"    -> {response}")
        results.append(response)

    out = sample.copy()
    out['concept_description'] = results
    test_path = os.path.join(SPATH, 'unk_descriptions_test.csv')
    os.makedirs(SPATH, exist_ok=True)
    out.to_csv(test_path, index=None)
    print(f"\nSaved test output: {test_path}", flush=True)


def main():
    if os.path.exists(FINAL_PATH):
        print(f"Found existing {FINAL_PATH}, skipping description generation.", flush=True)
        build_unk_concept_idx()
        return

    os.makedirs(CHUNK_DIR, exist_ok=True)

    full = build_target_table()
    print(f"Total unknown concepts (with decile variants): {full.shape[0]}", flush=True)

    chunks = np.array_split(full, NUM_CHUNKS)
    tasks = [(i, chunks[i].reset_index(drop=True)) for i in range(NUM_CHUNKS)]

    with mp.Pool(processes=NUM_CHUNKS) as pool:
        for _ in pool.imap_unordered(process_chunk, tasks):
            pass

    merge_chunks(NUM_CHUNKS)
    build_unk_concept_idx()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--test', type=int, default=0,
                        help='If > 0, run in test mode on N sampled concepts (serial).')
    args = parser.parse_args()

    if args.test > 0:
        run_test(args.test)
    else:
        main()
