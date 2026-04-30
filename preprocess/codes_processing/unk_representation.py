"""
    Yield representations of descriptions for "unk" concept IDs
    using the pre-trained DeBERTa at /remote/home/jmkim96/data/medrep/deberta_full.tar
    (no re-training; inference only).

    Input:
        1. /remote/home/jmkim96/data/medrep/unk_descriptions/unk_descriptions.csv
        2. /remote/home/jmkim96/data/medrep/deberta_full.tar
    Output:
        1. /remote/home/jmkim96/data/medrep/unk_concept_representation_description.npy
"""
import argparse
import os
import sys
import time
import datetime

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import DebertaTokenizer, DebertaForMaskedLM


parser = argparse.ArgumentParser()
parser.add_argument('--bs', type=int, default=32)
parser.add_argument('--num-workers', type=int, default=4)
parser.add_argument('--gpu', type=int, default=0,
                    help='GPU id to use for inference')
parser.add_argument('--csv-path', type=str,
                    default='/remote/home/jmkim96/data/medrep/unk_descriptions/unk_descriptions.csv')
parser.add_argument('--ckpt-path', type=str,
                    default='/remote/home/jmkim96/data/medrep/deberta_full.tar')
parser.add_argument('--save-path', type=str,
                    default='/remote/home/jmkim96/data/medrep/unk_concept_representation_description.npy')
parser.add_argument('--max-rel-pos', type=int, default=2048,
                    help='Extended max relative position (must match training).')
args = parser.parse_args()

torch.set_num_threads(32)


class TokenizedDataset(Dataset):
    def __init__(self, encodings):
        self.encodings = encodings

    def __len__(self):
        return self.encodings['input_ids'].shape[0]

    def __getitem__(self, idx):
        return {k: v[idx] for k, v in self.encodings.items()}


def load_model(ckpt_path, max_rel_pos, device):
    model = DebertaForMaskedLM.from_pretrained('microsoft/deberta-base')
    if hasattr(model.deberta.encoder, 'rel_embeddings'):
        model.deberta.encoder.rel_embeddings = torch.nn.Embedding(
            max_rel_pos, model.config.hidden_size)

    checkpoint = torch.load(ckpt_path, map_location='cpu', weights_only=False)
    state_dict = checkpoint['model'] if isinstance(checkpoint, dict) and 'model' in checkpoint else checkpoint
    state_dict = {k.replace('module.', '', 1): v for k, v in state_dict.items()}
    model.load_state_dict(state_dict)
    model.to(device)
    model.eval()
    return model


def main():
    device = torch.device(f'cuda:{args.gpu}' if torch.cuda.is_available() else 'cpu')
    print(f'Device: {device}')

    descriptions = pd.read_csv(args.csv_path)
    texts = descriptions['concept_description'].astype(str).tolist()
    print(f'# descriptions: {len(texts)}')

    tokenizer = DebertaTokenizer.from_pretrained('microsoft/deberta-base')
    encodings = tokenizer(texts, padding=True, truncation=True,
                          max_length=args.max_rel_pos, return_tensors='pt')

    ds = TokenizedDataset(encodings)
    dl = DataLoader(ds, batch_size=args.bs, shuffle=False,
                    num_workers=args.num_workers, pin_memory=True)

    model = load_model(args.ckpt_path, args.max_rel_pos, device)

    cls_reps = []
    prev_time = time.time()
    with torch.no_grad():
        for i, batch in enumerate(dl):
            batch = {k: v.to(device, non_blocking=True) for k, v in batch.items()}
            outputs = model(**batch, output_hidden_states=True)
            cls_reps.append(outputs.hidden_states[-1][:, 0, :].cpu())

            batches_done = i + 1
            batches_left = len(dl) - batches_done
            eta = datetime.timedelta(seconds=batches_left * (time.time() - prev_time))
            prev_time = time.time()
            sys.stdout.write(f'\r[Batch {batches_done}/{len(dl)}] ETA: {eta}')
    sys.stdout.write('\n')

    representations = torch.cat(cls_reps, dim=0).numpy()
    print(f'Representation shape: {representations.shape}')

    os.makedirs(os.path.dirname(args.save_path), exist_ok=True)
    np.save(args.save_path, representations)
    print(f'Saved: {args.save_path}')


if __name__ == '__main__':
    main()
