import pdb
from transformers import AutoTokenizer
from datasets import load_dataset, load_from_disk
import numpy as np
import torch
import random
import glob
import os
import hashlib
import json
from pathlib import Path


def set_seed(seed):
    np.random.seed(seed)
    torch.random.manual_seed(seed)


def get_tokenizer(model, **kwargs):
    try:
        return AutoTokenizer.from_pretrained(model, use_fast=False, **kwargs)
    except ValueError:
        return AutoTokenizer.from_pretrained(model, use_fast=True, **kwargs)





def _hf_dataset_cache_roots():
    roots = []
    if os.environ.get("HF_DATASETS_CACHE"):
        roots.append(os.environ["HF_DATASETS_CACHE"])
    if os.environ.get("HF_HOME"):
        roots.append(os.path.join(os.environ["HF_HOME"], "datasets"))
    roots.append(os.path.expanduser("~/.cache/huggingface/datasets"))
    deduped = []
    for root in roots:
        root = os.path.abspath(os.path.expanduser(root))
        if root not in deduped:
            deduped.append(root)
    return deduped


def _c4_arrow_paths(split):
    patterns = []
    for root in _hf_dataset_cache_roots():
        base = os.path.join(root, "allenai___c4", "default-*", "0.0.0", "*")
        if split == "train":
            patterns.append(os.path.join(base, "c4-train-*.arrow"))
        else:
            patterns.append(os.path.join(base, "c4-validation*.arrow"))

    paths = []
    for pattern in patterns:
        paths.extend(glob.glob(pattern))
    return sorted(set(paths))


def _load_c4_from_arrow_cache(split):
    try:
        from datasets import Dataset, concatenate_datasets
    except Exception:
        return None

    paths = _c4_arrow_paths(split)
    if not paths:
        return None

    datasets = [Dataset.from_file(path) for path in paths]
    if len(datasets) == 1:
        return datasets[0]
    return concatenate_datasets(datasets)


def _local_c4_data_files(split):
    roots = []
    if os.environ.get("C4_LOCAL_DATA_DIR"):
        roots.append(os.environ["C4_LOCAL_DATA_DIR"])
    roots.append(os.path.join(os.path.dirname(__file__), "local_datasets", "c4"))
    if os.environ.get("LM_EVAL_LOCAL_DATASET_ROOT"):
        roots.append(os.path.join(os.environ["LM_EVAL_LOCAL_DATASET_ROOT"], "c4"))

    filename = {
        "train": "c4-train.00000-of-01024.json.gz",
        "validation": "c4-validation.00000-of-00008.json.gz",
    }[split]
    for root in roots:
        path = os.path.join(os.path.abspath(os.path.expanduser(root)), "en", filename)
        if os.path.exists(path):
            return {split: path}
    return None


def _load_c4_split(split):
    local_data_files = _local_c4_data_files(split)
    if local_data_files is not None:
        return load_dataset("json", data_files=local_data_files, split=split)

    data_files = {
        "train": {"train": "en/c4-train.00000-of-01024.json.gz"},
        "validation": {"validation": "en/c4-validation.00000-of-00008.json.gz"},
    }
    try:
        return load_dataset("allenai/c4", data_files=data_files[split], split=split)
    except Exception as exc:
        fallback = _load_c4_from_arrow_cache(split)
        if fallback is not None:
            print(f"load allenai/c4 {split} from local arrow cache after load_dataset failed: {exc}")
            return fallback
        raise


DEFAULT_WIKITEXT2_PATH = Path("/home/linweikun/datasets/wikitext-2-raw-v1")


def local_wikitext2_path():
    path = os.environ.get("WIKITEXT2_PATH")
    if path:
        return Path(path).expanduser().resolve()
    if DEFAULT_WIKITEXT2_PATH.is_dir():
        return DEFAULT_WIKITEXT2_PATH.resolve()
    return None


def _file_identity(path):
    info = path.stat()
    return [str(path.resolve()), info.st_size, info.st_mtime_ns]


def dataset_cache_source(name):
    sources = {}
    if "wikitext2" in name or name == "mix":
        path = local_wikitext2_path()
        sources["wikitext2"] = (
            {"path": str(path), "files": [
                _file_identity(file) for file in sorted(path.rglob("*")) if file.is_file()
            ]} if path else "hf:wikitext/wikitext-2-raw-v1"
        )
    if "c4" in name or name == "mix":
        sources["c4"] = {}
        for split in ("train", "validation"):
            local = _local_c4_data_files(split)
            sources["c4"][split] = (
                _file_identity(Path(local[split])) if local else {
                    "hub": "allenai/c4",
                    "arrow_fallback": [_file_identity(Path(file)) for file in _c4_arrow_paths(split)],
                }
            )
    if "ptb" in name or name == "mix":
        sources["ptb"] = "hf:ptb_text_only/penn_treebank"
    if "pile" in name:
        sources["pile"] = _file_identity(Path(PILE_PATH))
    return sources


def data_cache_path(cache_dir, kind, model, dataset, seqlen, *, seed=None, nsamples=None, **extra):
    path = Path(model).expanduser()
    model_source = str(path.resolve()) if path.is_dir() else str(model)
    model_files = [
        _file_identity(file) for file in sorted(path.iterdir())
        if file.is_file() and file.suffix in {".json", ".txt", ".model", ".safetensors", ".bin"}
    ] if path.is_dir() else []
    key = {
        "model": model_source,
        "model_files": model_files,
        "tokenizer": {"source": model_source, "loader": "slow_then_fast"},
        "dataset": dataset,
        "dataset_source": dataset_cache_source(dataset),
        "seq_length": seqlen,
        "seed": seed,
        "nsamples": nsamples,
        **extra,
    }
    digest = hashlib.sha256(json.dumps(key, sort_keys=True).encode()).hexdigest()[:24]
    return Path(cache_dir) / f"{kind}_v3_{digest}.cache"


def save_data_cache(value, path, *, replace=True):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(f".tmp.{os.getpid()}")
    try:
        torch.save(value, temp)
        if replace:
            os.replace(temp, path)
        else:
            try:
                os.link(temp, path)
            except FileExistsError:
                return False
        return True
    finally:
        temp.unlink(missing_ok=True)


PILE_PATH = "/cpfs01/user/chenmengzhao/prompt_quantization/val.jsonl.zst"


def get_pile(nsamples, seed, seqlen, model):
    print("get_pile")
    traindata = load_dataset("json", data_files=PILE_PATH, split="train")

    tokenizer = get_tokenizer(model)
    trainenc = tokenizer("\n\n".join(traindata['text'][:1000]), return_tensors='pt')

    random.seed(seed)
    trainloader = []
    for _ in range(nsamples):
        i = random.randint(0, trainenc.input_ids.shape[1] - seqlen - 1)
        j = i + seqlen
        inp = trainenc.input_ids[:, i:j]
        tar = inp.clone()
        tar[:, :-1] = -100
        trainloader.append((inp, tar))
    return trainloader, None


def get_wikitext2(nsamples, seed, seqlen, model):
    print("get_wikitext2")
    local_path = local_wikitext2_path()
    if local_path is not None:
        dataset = load_from_disk(str(local_path))
        traindata, testdata = dataset["train"], dataset["test"]
        tokenizer = get_tokenizer(model, local_files_only=True)
    else:
        traindata = load_dataset("wikitext", "wikitext-2-raw-v1", split="train")
        testdata = load_dataset("wikitext", "wikitext-2-raw-v1", split="test")
        tokenizer = get_tokenizer(model)
    trainenc = tokenizer("\n\n".join(traindata['text']), return_tensors='pt')
    testenc = tokenizer("\n\n".join(testdata['text']), return_tensors='pt')

    
    random.seed(seed)
    trainloader = []
    # print('trainenc', trainenc.input_ids)
    for _ in range(nsamples):
        i = random.randint(0, trainenc.input_ids.shape[1] - seqlen - 1)
        j = i + seqlen
        inp = trainenc.input_ids[:, i:j]
        tar = inp.clone()
        tar[:, :-1] = -100
        trainloader.append((inp, tar))
    return trainloader, testenc

def get_ptb(nsamples, seed, seqlen, model):
    print("get_ptb")
    traindata = load_dataset('ptb_text_only', 'penn_treebank', split='train')
    valdata = load_dataset('ptb_text_only', 'penn_treebank', split='validation')


    tokenizer = get_tokenizer(model)

    trainenc = tokenizer("\n\n".join(traindata['sentence']), return_tensors='pt')
    testenc = tokenizer("\n\n".join(valdata['sentence']), return_tensors='pt')

    random.seed(seed)
    trainloader = []
    for _ in range(nsamples):
        i = random.randint(0, trainenc.input_ids.shape[1] - seqlen - 1)
        j = i + seqlen
        inp = trainenc.input_ids[:, i:j]
        tar = inp.clone()
        tar[:, :-1] = -100
        trainloader.append((inp, tar))
    return trainloader, testenc

def get_c4(nsamples, seed, seqlen, model):
    traindata = _load_c4_split('train') # hugging-face hub path: 'allenai/c4'
    valdata = _load_c4_split('validation') # hugging-face hub path: 'allenai/c4'


    tokenizer = get_tokenizer(model)

    random.seed(seed)
    trainloader = []
    for _ in range(nsamples):
        while True:
            i = random.randint(0, len(traindata) - 1)
            trainenc = tokenizer(traindata[i]['text'], return_tensors='pt')
            if trainenc.input_ids.shape[1] > seqlen:
                break
        i = random.randint(0, trainenc.input_ids.shape[1] - seqlen - 1)
        j = i + seqlen
        inp = trainenc.input_ids[:, i:j]
        tar = inp.clone()
        tar[:, :-1] = -100
        trainloader.append((inp, tar))

    random.seed(20)
    valenc = []
    for _ in range(256):
        while True:
            i = random.randint(0, len(valdata) - 1)
            tmp = tokenizer(valdata[i]['text'], return_tensors='pt')
            if tmp.input_ids.shape[1] > seqlen:
                break
        i = random.randint(0, tmp.input_ids.shape[1] - seqlen - 1)
        j = i + seqlen
        valenc.append(tmp.input_ids[:, i:j])
    valenc = torch.hstack(valenc)

    return trainloader, valenc 

def get_ptb_new(nsamples, seed, seqlen, model):
    print("get_ptb_new")
    traindata = load_dataset('ptb_text_only', 'penn_treebank', split='train')
    testdata  = load_dataset('ptb_text_only', 'penn_treebank', split='test')


    tokenizer = get_tokenizer(model)

    trainenc = tokenizer(" ".join(traindata["sentence"]), return_tensors="pt")
    testenc = tokenizer(" ".join(testdata ["sentence"]), return_tensors="pt")

    random.seed(seed)
    trainloader = []
    for _ in range(nsamples):
        i = random.randint(0, trainenc.input_ids.shape[1] - seqlen - 1)
        j = i + seqlen
        inp = trainenc.input_ids[:, i:j]
        tar = inp.clone()
        tar[:, :-1] = -100
        trainloader.append((inp, tar))
    return trainloader, testenc


def get_c4_new(nsamples, seed, seqlen, model):
    print("get_c4_new")
    traindata = _load_c4_split('train')
    valdata = _load_c4_split('validation')

    tokenizer = get_tokenizer(model)
    
    random.seed(seed)
    trainloader = []
    for _ in range(nsamples):
        while True:
            i = random.randint(0, len(traindata) - 1)
            trainenc = tokenizer(traindata[i]["text"], return_tensors="pt")
            if trainenc.input_ids.shape[1] > seqlen:
                break
        i = random.randint(0, trainenc.input_ids.shape[1] - seqlen - 1)
        j = i + seqlen
        inp = trainenc.input_ids[:, i:j]
        tar = inp.clone()
        tar[:, :-1] = -100
        trainloader.append((inp, tar))

    valenc = tokenizer(" ".join(valdata[:1100]["text"]), return_tensors="pt")
    valenc = valenc.input_ids[:, : (256 * seqlen)]
    return trainloader, valenc


def get_loaders(
    name, nsamples=128, seed=0, seqlen=2048, model='',
):
    if 'wikitext2' in name:
        return get_wikitext2(nsamples, seed, seqlen, model)
    if 'pile' in name:
        return get_pile(nsamples, seed, seqlen, model)
    if 'ptb' in name:
        if 'new' in name:
            return get_ptb_new(nsamples, seed, seqlen, model)  
        return get_ptb(nsamples, seed, seqlen, model)
    if 'c4' in name:
        if 'new' in name:
            return get_c4_new(nsamples, seed, seqlen, model)  
        return get_c4(nsamples, seed, seqlen, model)
    if 'mix' in name:
        wiki_train,wiki_val=get_wikitext2(nsamples//3, seed, seqlen, model)
        ptb_train,ptb_val=get_ptb(nsamples//3, seed, seqlen, model)
        c4_train,c4_val=get_c4(nsamples//3, seed, seqlen, model)
        train=wiki_train+ptb_train+c4_train
        val=None
        return train,val
