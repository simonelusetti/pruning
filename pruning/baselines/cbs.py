"""Run the official CBS-S selection classes on the shared SimpleNN checkpoint."""
from __future__ import annotations

import copy
import json
import os
from pathlib import Path
import sys

import numpy as np
import torch
from torch.utils.data import DataLoader, Subset, TensorDataset


def main():
    repo, target, seed, options = sys.argv[1:]
    target, seed, options = float(target), int(seed), json.loads(options)
    sys.path.insert(0, repo)
    from options import get_parser
    from utils.masking_utils import get_wrapped_model
    from utils.checkpoints import get_unwrapped_model
    import policies
    from policies.pruners import CombinatorialPruner
    from pruning.paths import BASELINE_CACHE, CHECKPOINTS
    from pruning.models.mnist import SimpleNN, _idx
    from pruning.baselines.native_profile import record_mnist

    sys.argv = [sys.argv[0]]
    args = get_parser()
    root = Path(os.environ['PRUNING_NATIVE_OUTPUT'])
    os.chdir(root)
    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.set_num_threads(8)
    device = torch.device(os.environ['PRUNING_NATIVE_DEVICE'])
    model = SimpleNN()
    model.load_state_dict(torch.load(CHECKPOINTS / 'berman/simplenn_mnist_official.pt', map_location='cpu'))
    dense = copy.deepcopy(model)
    raw = BASELINE_CACHE / 'berman/mnist'
    train = TensorDataset(_idx(raw / 'train-images-idx3-ubyte.gz', True), _idx(raw / 'train-labels-idx1-ubyte.gz', False))
    test = TensorDataset(_idx(raw / 't10k-images-idx3-ubyte.gz', True), _idx(raw / 't10k-labels-idx1-ubyte.gz', False))
    model = get_wrapped_model(model).to(device).eval()
    names = ['net.0', 'net.2', 'net.4']
    parameters = [model.get_submodule(n).weight for n in names]
    ids = torch.randperm(len(train), generator=torch.Generator().manual_seed(seed))[:1000]
    data = root / 'prob_regressor_data'
    data.mkdir()
    args.arch, args.dset, args.seed = 'simplenn', 'mnist', seed
    args.num_samples = args.fisher_subsample_size = 1000
    args.fisher_mini_bsz = 1
    args.fisher_inv_path = str(data / 'calibration')
    Path(args.fisher_inv_path).mkdir()
    args.wgh_path = str(data / f'simplenn_mnist_1000samples_1000batches_{seed}seed.pkl')
    args.idx_2_module_path = str(data / 'index.npy')
    args.greedy_dir, args.greedy_path = str(root / 'greedy'), None
    args.target_sparsity, args.batch_size = target, 64
    args.disable_log_soft, args.ignore_prefix = True, True
    args.not_update_weights, args.update_weight_online = True, False
    args.greedy_method, args.init_method, args.when_to_greedy = 'greedy', 'mag_perb', 'online'
    args.max_iter, args.threshold = options['max_iterations'], options['threshold']
    args.range, args.max_no_match = options['range'], options['max_no_match']
    args.max_mag_perb, args.max_N_fluctation = options['magnitude_perturbations'], 5
    args.swap_one_per_iter = False
    args.offload_grads, args.has_first_order_term_in_obj = False, False
    args.run_dir = str(root)
    gradients = []
    for x, y in DataLoader(Subset(train, ids), batch_size=1, shuffle=False):
        loss = torch.nn.functional.cross_entropy(model(x.to(device)), y.to(device))
        gradients.append(torch.cat([g.flatten() for g in torch.autograd.grad(loss, parameters)]).detach().cpu())
    import pickle
    with open(args.wgh_path, 'wb') as stream:
        pickle.dump({'g': torch.stack(gradients).numpy(), 'gTw': None,
                     'W': torch.cat([p.detach().flatten().cpu() for p in parameters]).numpy(), 'F': None}, stream)
    del gradients
    pruner = CombinatorialPruner(model, args, epochs=[0, 1, 1], weight_only=True,
                                initial_sparsity=0., target_sparsity=target, modules=names, keep_pruned=True)
    active, _ = pruner.on_epoch_begin(train, ids.numpy(), device, 0, 1, test)
    if not active:
        raise RuntimeError("Official CBS pruner was not activated")
    for name in names:
        model.get_submodule(name).apply_masks_to_data()
    model = get_unwrapped_model(model)
    record_mnist([dense.to(device), model], test, torch.nn.functional.cross_entropy)


if __name__ == '__main__':
    main()
