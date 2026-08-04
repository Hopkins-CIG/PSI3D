import os, pickle, sys, torch

cur_dir = os.path.dirname(__file__)
sys.path.append(cur_dir)
sys.path.append(os.path.join(cur_dir, 'dnnlib'))
sys.path.append(os.path.join(cur_dir, 'torch_utils'))

from torch_utils import distributed as dist

def create_edm(**kwargs):

    dist.init()

    if dist.get_rank() != 0:
        torch.distributed.barrier()

    network_pkl = kwargs['model_path']
    print(f'Loading network from "{network_pkl}"...')

    with open(network_pkl, "rb") as f:
        model = pickle.load(f)['ema']

    return model