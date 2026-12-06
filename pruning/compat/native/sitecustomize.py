"""Resolve the requested corpus explicitly for legacy dataset libraries against the current Hub layout."""
import functools
import json
import os

import datasets

_load_dataset = datasets.load_dataset
_sources = json.loads(os.environ.get("PRUNING_NATIVE_DATA_SOURCES", "{}"))


@functools.wraps(_load_dataset)
def load_dataset(path, *args, **kwargs):
    # Legacy auto-parquet discovery can silently combine WikiText configurations and pick WikiText-103.
    if path in {"wikitext", "Salesforce/wikitext"} and "wikitext" in _sources:
        name = args[0] if args else kwargs.pop("name", None)
        if name != "wikitext-2-raw-v1":
            raise ValueError(f"Native baselines require wikitext-2-raw-v1, got {name!r}")
        source = _sources["wikitext"]
        base = f"https://huggingface.co/datasets/{source['repo']}/resolve/{source['revision']}/{name}"
        files = {split: f"{base}/{split}-00000-of-00001.parquet" for split in ("train", "test", "validation")}
        kwargs.pop("revision", None)
        kwargs["data_files"] = files
        return _load_dataset("parquet", name=name, **kwargs)
    if path in _sources:
        source = _sources[path]
        path = source["repo"]
        kwargs.setdefault("revision", source["revision"])
    # C4's Hub metadata lists other splits even when the original program requests one explicit shard.
    kwargs.setdefault("verification_mode", "no_checks")
    return _load_dataset(path, *args, **kwargs)


datasets.load_dataset = load_dataset

if os.environ.get("PRUNING_NATIVE_PROGRAM") == "osscar":
    from transformers import AutoTokenizer
    _load_tokenizer = AutoTokenizer.from_pretrained

    @functools.wraps(_load_tokenizer)
    def load_tokenizer(*args, **kwargs):
        kwargs["cache_dir"] = os.environ["TRANSFORMERS_CACHE"]
        return _load_tokenizer(*args, **kwargs)

    AutoTokenizer.from_pretrained = load_tokenizer
