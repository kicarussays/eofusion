import os
import sys
from pathlib import Path
import argparse
parser = argparse.ArgumentParser()
parser.add_argument('--seed', type=int, 
                    help='Random seed', default=100)
parser.add_argument('--hosp', type=str, 
                    help='ukb or su', default='su')
parser.add_argument('--model', type=str, 
                    help='behrt, behrt-de, medbert', default='behrt-de')
parser.add_argument('--rep-type', type=str, default='description',
                    help='Select representation type')

# argument for multi-gpu
parser.add_argument('--num-workers', type=int, default=4, help='')
parser.add_argument("--gpu-devices", type=int, nargs='+', default=None, help="")
parser.add_argument('--gpu', default=None, type=int, help='GPU id to use.')
# parser.add_argument('--dist-url', default='tcp://127.0.0.1:4567', type=str, help='')
parser.add_argument('--dist-port', default=4567, type=int, help='')
parser.add_argument('--dist-backend', default='nccl', type=str, help='')
parser.add_argument('--rank', default=0, type=int, help='')
parser.add_argument('--world-size', default=1, type=int, help='')
parser.add_argument('--distributed', action='store_true', help='')
args = parser.parse_args()


def finish_check(path):
    f = open(path, 'r')
    lines = f.readlines()
    flag = False
    for line in lines:
        line = line.strip()  
        if 'Early stopping activated' in line or 'Epoch [100/100]' in line:
            flag = True
            break
    return flag


abspath = '/remote/home/jmkim96/projects/eofusion/'
spath = os.path.join(abspath, f'usedata/{args.hosp}/')
tpath = os.path.join(abspath, f'usedata/{args.hosp}/tokens/')
rpath = os.path.join(abspath, f'results/{args.hosp}/pretraining/')
rep_path = '/remote/home/jmkim96/data/medrep/'

param_option = f'rep_type={args.rep_type}'
args.logpth = os.path.join(rpath, f'logs/{args.model}+{param_option}.log')
args.savepth = os.path.join(rpath, f'saved/{args.model}+{param_option}.tar')
if os.path.exists(args.logpth):
    if finish_check(args.logpth):
        print("Fin.")
        sys.exit(1)

import numpy as np
import pandas as pd
import torch
import torch.multiprocessing as mp
import yaml
from transformers import BertConfig
torch.set_num_threads(32)


gpu_devices = ','.join([str(id) for id in args.gpu_devices])
os.environ["CUDA_VISIBLE_DEVICES"] = gpu_devices
os.environ["NCCL_TIMEOUT"] = '1200'
os.environ["MASTER_PORT"] = '12355'
ngpus_per_node = torch.cuda.device_count()
args.world_size = ngpus_per_node * args.world_size
args.dist_url = f'tcp://127.0.0.1:{args.dist_port}'


sys.path.append(os.path.join(abspath, 'codes'))
from src.utils import seedset, pickleload, DotDict, finish_check
from src.dataset import MLM_Dataset
from src.trainer import EHRTrainer
from src.baseline_models import (
    BehrtForMaskedLM,
    MedbertForMaskedLM)
configpath = os.path.join(abspath, f'codes/train/configs/{args.model}.yaml')


def main():
    with open(configpath, 'r') as f: 
        config = yaml.safe_load(f)
        args.bs = config['trainconfig']['bs']
        args.lr = config['trainconfig']['lr']
        args.max_epoch = config['trainconfig']['max_epoch']
        config['bertconfig']['rep_type'] = args.rep_type
        config = DotDict(**config)
            
    print('\n', args, '\n')
    seedset(args.seed)
    os.makedirs(os.path.join(rpath, f'logs'), exist_ok=True)
    os.makedirs(os.path.join(rpath, f'saved'), exist_ok=True)
    
    vocab = torch.load(os.path.join(spath, 'vocab.pt'))
    load_dataloader = {}
    for split in ('train', 'valid'):
        token = pickleload(os.path.join(tpath, f'Pretraining_tokens_{split}.pkl'))
        token['age'] = torch.clamp(token['age'], min=0, max=config.bertconfig.max_age-1)
        if args.model != 'behrt-de':
            token = {k: v for k, v in token.items() if k != 'domain'}
        if args.model == 'medbert':
            token['plos_target'] = torch.Tensor(
                pickleload(os.path.join(tpath, f'Pretraining_plos_{split}.pkl')))

        load_dataloader[split] = MLM_Dataset(
            token,
            vocabulary=vocab,
            masked_ratio=config.datasetconfig.masked_ratio,
            ignore_special_tokens=True,)


    bertconfig = BertConfig(vocab_size=len(vocab), **config.bertconfig)
    if args.model in ('behrt', 'behrt-de'):
        model = BehrtForMaskedLM(bertconfig)
    elif args.model == 'medbert':
        model = MedbertForMaskedLM(bertconfig)
    else:
        assert "Cannot applicable the model"
    
    resume = os.path.exists(args.savepth)

    if args.rep_type != 'none':
        vocab_keys = list(vocab.keys())
        num_special = sum(
            1 for k in vocab_keys
            if k.startswith('[') or k in ('M', 'F') or k.startswith('race_')
        )
        assert all(
            (k.startswith('[') or k in ('M', 'F') or k.startswith('race_'))
            for k in vocab_keys[:num_special]
        ), 'Special tokens must occupy the leading positions of the vocabulary.'

        selected_representation_path = os.path.join(
            rep_path, f'concept_representation_{args.rep_type}_{args.hosp}.npy')
        rep_rows = np.load(selected_representation_path, mmap_mode='r').shape[0]
        assert rep_rows == len(vocab), (
            f'representation({rep_rows}) != vocab({len(vocab)}); '
            f'run codes/preprocess/select_representation.py first.')

        from src.embeddings import PartiallyTrainableEmbedding
        if resume:
            init_weight = torch.zeros(len(vocab), bertconfig.hidden_size)
        else:
            init_weight = torch.tensor(
                np.load(selected_representation_path), dtype=torch.float32)

        model.bert.embeddings.concept_embeddings = PartiallyTrainableEmbedding(
            init_weight, num_trainable=num_special,
        )
        print(f'[concept_embeddings] trainable rows = {num_special}, '
              f'frozen rows = {init_weight.shape[0] - num_special}')

    if resume:
        print('\n\nSaved file exists.\n\n')
        checkpoint = torch.load(args.savepth, map_location='cpu')
        from collections import OrderedDict
        new_state_dict = OrderedDict()
        for k, v in checkpoint['model'].items():
            name = k.replace("module.", "")
            new_state_dict[name] = v
        args.first_iter = checkpoint["epoch"] + 1
        if args.first_iter >= 100:
            print('Fin.')
            sys.exit(1)
        model.load_state_dict(new_state_dict)
    else:
        args.first_iter = 0

    Trainer = EHRTrainer(
        model=model,
        train_dataset=load_dataloader['train'],
        valid_dataset=load_dataloader['valid'],
        args=args,
    )

    if ngpus_per_node == 1:
        Trainer.train(0, ngpus_per_node, args)
    else:
        mp.spawn(Trainer.train, nprocs=ngpus_per_node, args=(ngpus_per_node, args))


if __name__ == '__main__':
    main()

