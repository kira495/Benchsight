"""Frozen offline E5 features, content-addressed and independent of outcomes.

Preparation is explicit. Inference never contacts Hugging Face. Chunk pooling
uses first, mean, and last vectors so long tasks retain more than their prefix.
"""
from dataclasses import dataclass, asdict
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy import sparse


MODEL_ID = 'intfloat/multilingual-e5-small'


@dataclass(frozen=True)
class SemanticConfig:
    model_path: str
    revision: str
    cache_path: str
    content_tokens: int = 480
    max_windows: int = 8
    preprocessing: str = 'query-masked-mean-first-mean-last-v1'

    def __post_init__(self):
        if len(self.revision) != 40 or any(c not in '0123456789abcdef' for c in self.revision):
            raise ValueError('Semantic model requires an immutable 40-character revision')
        if not 1 <= self.content_tokens <= 480 or not 1 <= self.max_windows <= 8:
            raise ValueError('Invalid semantic window limits')


def prepare_encoder(destination: Path, cache: Path) -> SemanticConfig:
    from huggingface_hub import HfApi, snapshot_download
    revision = HfApi(token=False).model_info(MODEL_ID).sha
    snapshot_download(MODEL_ID, revision=revision, local_dir=destination, token=False,
                      allow_patterns=['*.json', '*.safetensors', 'tokenizer.model', '*.txt'])
    config = SemanticConfig(str(destination.resolve()), revision, str(cache.resolve()))
    manifest = {'model_id': MODEL_ID, **asdict(config), 'files': {
        str(p.relative_to(destination)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in sorted(destination.rglob('*')) if p.is_file() and '.cache' not in p.parts}}
    (destination / 'encoder_manifest.json').write_text(json.dumps(manifest, indent=2)+'\n')
    return config


def window_starts(length: int, width: int, maximum: int) -> list[int]:
    if length <= width:
        return [0]
    count = min(maximum, int(np.ceil(length/width)))
    return sorted(set(np.linspace(0, length-width, count, dtype=int).tolist()))


class SemanticBlock:
    group = 'item_semantic'

    def __init__(self, config: SemanticConfig):
        self.config = config
        self._tokenizer = self._model = None

    def __getstate__(self):
        return {'config': self.config, '_tokenizer': None, '_model': None}

    def cache_key(self, content: str) -> str:
        provenance = {k: v for k, v in asdict(self.config).items() if k not in ('model_path', 'cache_path')}
        return hashlib.sha256((json.dumps(provenance, sort_keys=True)+'\0'+content).encode()).hexdigest()

    def _load(self):
        if self._model is None:
            from transformers import AutoModel, AutoTokenizer
            self._tokenizer = AutoTokenizer.from_pretrained(self.config.model_path, local_files_only=True, trust_remote_code=False)
            self._model = AutoModel.from_pretrained(self.config.model_path, local_files_only=True, trust_remote_code=False).cpu().eval()

    def _embed(self, content: str) -> np.ndarray:
        import torch
        self._load()
        tokenizer = self._tokenizer
        tokens = tokenizer.encode(content, add_special_tokens=False, truncation=False)
        prefix = tokenizer.encode('query: ', add_special_tokens=False)
        windows = [tokenizer.prepare_for_model(prefix+tokens[start:start+self.config.content_tokens],
                   add_special_tokens=True, return_attention_mask=True, truncation=True, max_length=512)
                   for start in window_starts(len(tokens), self.config.content_tokens, self.config.max_windows)]
        batch = tokenizer.pad(windows, padding=True, return_tensors='pt')
        with torch.inference_mode():
            hidden = self._model(**batch).last_hidden_state
            mask = batch['attention_mask'].unsqueeze(-1)
            pooled = (hidden*mask).sum(1)/mask.sum(1).clamp(min=1)
            pooled = torch.nn.functional.normalize(pooled, dim=1).numpy()
        mean = pooled.mean(0)
        mean /= max(np.linalg.norm(mean), 1e-12)
        result = np.concatenate([pooled[0], mean, pooled[-1]])
        return (result/max(np.linalg.norm(result), 1e-12)).astype(np.float32)

    def encode(self, records, *, fit=False):
        from .features import EncodedBlock, clean
        unique = {}
        indices = [unique.setdefault(clean(r.get('item_content')), len(unique)) for r in records]
        root = Path(self.config.cache_path)
        root.mkdir(parents=True, exist_ok=True)
        vectors = []
        for text in unique:
            path = root / (self.cache_key(text)+'.npy')
            if path.exists():
                vector = np.load(path, allow_pickle=False)
            else:
                vector = self._embed(text)
                temporary = path.with_suffix('.tmp')
                with temporary.open('wb') as stream:
                    np.save(stream, vector, allow_pickle=False)
                temporary.replace(path)
            if vector.shape != (1152,) or not np.isfinite(vector).all():
                raise ValueError(f'Invalid semantic cache entry: {path}')
            vectors.append(vector)
        return EncodedBlock(sparse.csr_matrix(np.asarray(vectors)), np.asarray(indices, dtype=np.int64))
