"""Локальное дообучение русскоязычных энкодеров."""
import os, re, hashlib
from pathlib import Path
import numpy as np
from core import names, verticals, service_marks, SEED

GPU_PAUSE_MS = 0
COOL_AT = None
NEXT_TEMP_CHECK = 0.0


def temperature_c():
    import subprocess
    result = subprocess.run(
        ["nvidia-smi", "--query-gpu=temperature.gpu", "--format=csv,noheader,nounits"],
        text=True, capture_output=True, check=True, timeout=10,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    return max(int(v.strip()) for v in result.stdout.splitlines() if v.strip())


def cool_if_needed():
    """По запросу приостанавливаем только обучение, без изменения настроек GPU."""
    import time
    global NEXT_TEMP_CHECK
    if COOL_AT is None or time.monotonic() < NEXT_TEMP_CHECK:
        return
    temp = temperature_c()
    if temp >= COOL_AT:
        print(f"Температура GPU {temp} °C, перерыв до {COOL_AT-7} °C", flush=True)
        deadline = time.monotonic() + 300
        while temp > COOL_AT - 7:
            if time.monotonic() >= deadline:
                raise RuntimeError("За пять минут температура не снизилась до заданной цели.")
            time.sleep(4)
            temp = temperature_c()
    NEXT_TEMP_CHECK = time.monotonic() + 2.0


def yield_gpu():
    if GPU_PAUSE_MS or COOL_AT is not None:
        import time
        import torch
        torch.cuda.synchronize()
        if GPU_PAUSE_MS:
            time.sleep(GPU_PAUSE_MS / 1000)
        cool_if_needed()


os.environ["CUBLAS_WORKSPACE_CONFIG"] = ":4096:8"
os.environ["TOKENIZERS_PARALLELISM"] = "false"
os.environ["HF_HUB_DISABLE_TELEMETRY"] = "1"

def reproducible_gpu():
    import torch
    import warnings
    # При локальном запуске без виджетов работают обычные текстовые индикаторы.
    warnings.filterwarnings("ignore", message=r"IProgress not found\. Please update jupyter and ipywidgets.*")
    torch.set_num_threads(2)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True

def gpu_available():
    from importlib.util import find_spec
    if find_spec("torch") is None or find_spec("transformers") is None:
        return False
    import torch
    return torch.cuda.is_available()

def prepare_gpu():
    reproducible_gpu()
    import torch
    from transformers import AutoTokenizer
    device = torch.device("cuda")
    source, options = model_source()
    tokenizer = AutoTokenizer.from_pretrained(source, **options)
    return tokenizer, device


MODEL_ID = "cointegrated/rubert-tiny2"
REVISION = "e8ed3b0c8bbf4fb6984c3de043bf7d2f4e5969ae"
MAX_TOKENS = 160
BATCH_SIZE = 96
N_EPOCHS = 4

def model_source():
    local = Path(os.environ.get("AVITO_RUBERT", "rubert_tiny2"))
    if (local / "model.safetensors").exists():
        return str(local), {"local_files_only": True}
    return MODEL_ID, {"revision": REVISION}

def compact(text):
    text = service_marks.sub(" ", text)
    text = re.sub(r"\[(?:MASK|SEP|CLS|UNK|PAD)\]", " ", text, flags=re.I)
    return " ".join(text.split())


def numeric_context(r):
    # Признаки фиксированы и не используют разметку других строк.
    d = re.sub(r"\D", "", r.number)
    return [
        np.log1p(r.value) / 15, min(len(d), 9) / 9,
        (len(d) - len(d.rstrip("0"))) / 6, d.endswith(("0", "5")),
        bool(r.unit), bool(r.currency), not d, r.is_max,
        r.count == 1, r.order == 0, r.order == r.count - 1, min(r.count, 10) / 10,
        r.turn == 0, r.turn == r.turns - 1, r.turn / max(r.turns - 1, 1),
        not r.left.strip(), not r.right.strip(), r.right.strip().startswith("?"),
        *[r.category == v for v in verticals],
    ]


def batches(indices, lengths, batch_size, rng=None):
    # Близкие по длине примеры в одном батче экономят память. При обучении мешаем батчи.
    order = np.asarray(indices)
    if rng is not None:
        order = rng.permutation(order)
    groups = (lengths[order] + 31) // 32
    order = order[np.argsort(groups, kind="stable")]
    parts = [order[start:start + batch_size] for start in range(0, len(order), batch_size)]
    if rng is not None:
        rng.shuffle(parts)
    for ids in parts:
        width = min(MAX_TOKENS, ((int(lengths[ids].max()) + 7) // 8) * 8)
        yield ids, width


def new_network(n_numeric, device, seed):
    import torch
    from torch import nn
    from transformers import AutoModel
    torch.manual_seed(seed)
    source, options = model_source()

    class PriceClassifier(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = AutoModel.from_pretrained(
                source, **options, use_safetensors=True, add_pooling_layer=False,
                attn_implementation="eager")
            hidden = self.encoder.config.hidden_size
            self.norm = nn.LayerNorm(2 * hidden)
            self.classifier = nn.Sequential(
                nn.Dropout(0.15), nn.Linear(2 * hidden + n_numeric, 128),
                nn.GELU(), nn.Dropout(0.10), nn.Linear(128, 1),
            )

        def forward(self, data, idx, width):
            ids = data["ids"][idx, :width]
            hidden = self.encoder(input_ids=ids, attention_mask=ids.ne(data["pad"])).last_hidden_state
            mark = data["focus"][idx]
            target = hidden[torch.arange(ids.size(0), device=ids.device), mark]
            representation = self.norm(torch.cat([hidden[:, 0], target], dim=1))
            inp = torch.cat([representation, data["num"][idx]], dim=1)
            return self.classifier(inp).squeeze(1).float()

    return PriceClassifier().to(device)


BASE_ID = "DeepPavlov/rubert-base-cased"
BASE_REF = "4036cab694767a299f2b9e6492909664d9414229"
BASE_SHA = "e5691c9cb13c98d396ae2e584f4d01a098fc9416a882425ece4359b807730890"
BASE_BATCH = 48
BASE_EPOCHS = 3

def base_source():
    folder = Path(os.environ.get("AVITO_RUBERT_BASE", "rubert_base"))
    if not (folder / "pytorch_model.bin").exists():
        from huggingface_hub import snapshot_download
        folder = Path(snapshot_download(BASE_ID, revision=BASE_REF,
                      allow_patterns=["config.json", "special_tokens_map.json", "tokenizer_config.json",
                                      "vocab.txt", "pytorch_model.bin"]))
    with (folder / "pytorch_model.bin").open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != BASE_SHA:
            raise ValueError("Неверная контрольная сумма RuBERT-base")
    return str(folder)


def new_base_network(source, n_numeric, device, seed):
    import torch
    from torch import nn
    from transformers import AutoModel
    torch.manual_seed(seed)

    class LargeBidModel(nn.Module):
        def __init__(self):
            super().__init__()
            from transformers.utils import logging as transformer_log
            level = transformer_log.get_verbosity()
            try:
                # У старого чекпоинта есть головы предобучения. Проверяем ниже,
                # что пропущены только они и неиспользуемый пулер.
                transformer_log.set_verbosity_error()
                self.encoder, info = AutoModel.from_pretrained(
                    source, local_files_only=True, trust_remote_code=False, weights_only=True,
                    use_safetensors=False, add_pooling_layer=False, output_loading_info=True,
                    attn_implementation="eager")
            finally:
                transformer_log.set_verbosity(level)
            assert not info["missing_keys"] and not info["mismatched_keys"] and not info["error_msgs"]
            assert all(key.startswith(("pooler.", "cls.")) for key in info["unexpected_keys"])
            self.encoder.embeddings.requires_grad_(False)
            for layer in self.encoder.encoder.layer[:6]:
                layer.requires_grad_(False)
            hidden = self.encoder.config.hidden_size
            self.norm = nn.LayerNorm(2 * hidden)
            self.classifier = nn.Sequential(
                nn.Dropout(.15), nn.Linear(2 * hidden + n_numeric, 192),
                nn.GELU(), nn.Dropout(.1), nn.Linear(192, 1),
            )

        def freeze_dropout(self):
            self.encoder.embeddings.eval()
            for layer in self.encoder.encoder.layer[:6]:
                layer.eval()

        def forward(self, data, idx, width):
            ids = data["ids"][idx,:width]
            hidden = self.encoder(input_ids=ids, attention_mask=ids.ne(data["pad"])).last_hidden_state
            pos = data["focus"][idx]
            target = hidden[torch.arange(ids.size(0), device=ids.device), pos]
            h = self.norm(torch.cat([hidden[:,0], target], dim=1))
            inp = torch.cat([h, 3 * data["num"][idx]], dim=1)
            return self.classifier(inp).squeeze(1).float()

    return LargeBidModel().to(device)
