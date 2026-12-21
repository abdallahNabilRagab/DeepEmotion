"""Central project settings; change values here only."""
from pathlib import Path
ROOT = Path(__file__).resolve().parents[1]
DATA, ARTIFACTS, RESULTS = (ROOT / x for x in ('data','artifacts','results'))
LABELS = ['sadness','joy','love','anger','fear','surprise']
DATASET = 'dair-ai/emotion'
SUBSET = 'split'
SEED = 45
VOCAB_SIZE = 12000
MAX_LENGTH = 64
EMBEDDING = 64
EPOCHS = 10
PATIENCE = 2
BATCH_SIZE = 64
LEARNING_RATE = 0.001
PIPELINE_VERSION = 1

def ensure_dirs():
    for p in (DATA, ARTIFACTS, RESULTS): p.mkdir(parents=True, exist_ok=True)
