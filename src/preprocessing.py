"""One shared tokenizer for training and inference; vocabulary is train-only."""
import hashlib
import json
import re
import unicodedata
from collections import Counter
import numpy as np
from .config import VOCAB_SIZE, MAX_LENGTH
TOKEN = re.compile(r"[a-z0-9]+(?:'[a-z0-9]+)*")

def tokenize(text):
    text = unicodedata.normalize('NFKC', str(text)).lower().replace('’', "'")
    text = re.sub(r'https?://\S+|www\.\S+', ' urltoken ', text)
    text = re.sub(r'@\w+', ' usertoken ', text)
    return TOKEN.findall(text)

def normalized(text):
    return ' '.join(tokenize(text))

def fit_vocab(texts, max_words=VOCAB_SIZE):
    counts = Counter(t for text in texts for t in tokenize(text))
    words = sorted(counts, key=lambda w: (-counts[w], w))[:max_words-2]
    return {word: i+2 for i, word in enumerate(words)}

def encode(texts, vocab, length=MAX_LENGTH):
    result = np.zeros((len(texts), length), dtype=np.int32)
    for i, text in enumerate(texts):
        ids = [vocab.get(w, 1) for w in tokenize(text)][:length]
        result[i, :len(ids)] = ids
    return result

def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False), encoding='utf-8')
    tmp.replace(path)

def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))

def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(',',':')).encode()).hexdigest()
