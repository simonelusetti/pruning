"""Run the authors' Berman sweep unchanged, also recording at every evaluation the per-example test cross-entropy on
the held-out indices our methods are scored on. Only the evaluation call is wrapped; pruning is untouched.

    python berman_loss.py CONFIG INDICES OUTPUT     (from the authors' repository root)"""
import json
import os
import sys
import torch
from torch.nn import functional as F

config, indices, output = sys.argv[1:]
sys.path.insert(0, os.getcwd())
import src.run_pruning as program  # noqa: E402

keep, losses, evaluate = torch.tensor(json.loads(open(indices).read())), [], program.evaluate_metrics
profiles = []


@torch.no_grad()
def evaluate_metrics(model, dataloader, names=None, device="cpu"):
    model.eval()
    values = torch.cat([F.cross_entropy(model(x.to(device)), y.to(device), reduction="none").cpu() for x, y in dataloader])
    losses.append(values.double()[keep].tolist())
    if "PRUNING_CHECKPOINT_DIR" in os.environ:
        from pruning.checkpoints import save_model
        save_model(model, os.environ["PRUNING_CHECKPOINT_DIR"], len(losses) - 1,
                   metadata={"program": "berman", "evaluation": len(losses) - 1})
    if "PRUNING_INFERENCE" in os.environ:
        from pruning.profiling import measure_model
        settings = json.loads(os.environ["PRUNING_INFERENCE"])
        data = torch.utils.data.Subset(dataloader.dataset, keep.tolist())
        loader = torch.utils.data.DataLoader(data, batch_size=settings["profiling"]["batch_size"],
                                            generator=torch.Generator().manual_seed(0))
        x, _ = next(iter(loader))
        profiles.append(measure_model(model, (x,), {}, device, settings["compaction"], settings["profiling"]))
    return evaluate(model, dataloader, names, device)


program.evaluate_metrics = evaluate_metrics
sys.argv = [program.__file__, config]
program.main()
with open(output, "w") as stream:
    json.dump(losses, stream)
if profiles:
    with open(str(os.path.join(os.path.dirname(output), "reporting_inference.json")), "w") as stream:
        json.dump(profiles[1:], stream)
