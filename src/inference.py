"""Single inference implementation shared by CLI and Streamlit."""
from .config import ARTIFACTS, PIPELINE_VERSION, LABELS
from .preprocessing import read_json, encode, tokenize

class EmotionPredictor:
    def __init__(self, folder=ARTIFACTS/'selected'):
        import tensorflow as tf
        self.prep=read_json(folder/'preprocessing.json')
        if self.prep['pipeline_version']!=PIPELINE_VERSION or self.prep['labels']!=LABELS: raise ValueError('Incompatible preprocessing artifact')
        self.model=tf.keras.models.load_model(folder/'model.keras',compile=False)
    def predict(self,text):
        if not tokenize(text): raise ValueError('Enter a non-empty English text.')
        x=encode([text],self.prep['vocabulary'],self.prep['max_length'])
        probs=self.model(x,training=False).numpy()[0]
        return sorted([(name,float(p)) for name,p in zip(self.prep['labels'],probs)],key=lambda item:-item[1])
