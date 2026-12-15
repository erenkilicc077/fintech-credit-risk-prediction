import os
from hashlib import sha256

REVISION = "fe80faa4a8fbf0844916e9e6933da7984f9ec229"


def load_bilge():
    os.environ["HF_HUB_OFFLINE"] = "1"
    import sys
    os.environ.setdefault('HF_MODULES_CACHE', os.path.join(sys.prefix, 'hf_modules'))
    from huggingface_hub.constants import HF_HUB_CACHE
    from pathlib import Path
    import torch
    from sentence_transformers import SentenceTransformer

    folder = Path(HF_HUB_CACHE) / "models--BILGEM-AI--Bilge-embedding-1B" / "snapshots" / REVISION
    code = folder / "modeling_llama_bidirect.py"
    if not code.exists():
        raise FileNotFoundError("Bilge dosyaları eksik. README kurulum adımlarına bak.")
    if sha256(code.read_bytes()).hexdigest() != "b60c0798118039bbcef5f54058703870d400c72eb99ba7244e0dbce6f46680d3":
        raise ValueError("Bilge model kodu beklenen sürümle eşleşmedi.")
    return SentenceTransformer(str(folder), device="cpu", trust_remote_code=True,
                               local_files_only=True, model_kwargs={"dtype": torch.float32})


