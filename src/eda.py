"""Five distinct visualizations; text exploration is restricted to training data."""
from collections import Counter
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
from .config import LABELS, RESULTS
from .preprocessing import tokenize

def explore(frames,manifest):
    out=RESULTS/'eda'; out.mkdir(parents=True,exist_ok=True)
    df=frames['train'].copy(); df['words']=df.text.map(lambda t:len(tokenize(t)))
    df['emotion']=df.label.map(dict(enumerate(LABELS)))
    pd.DataFrame(manifest['audit']).to_csv(out/'data_audit.csv',index=False)
    df.groupby('emotion').words.describe().to_csv(out/'length_statistics.csv')
    def save(name):
        plt.tight_layout(); plt.savefig(out/(name+'.png'),dpi=180,bbox_inches='tight'); plt.close()
    plt.figure(figsize=(7,4)); plt.bar(list(frames),[len(f) for f in frames.values()],color='#527eaa'); plt.ylabel('Samples'); plt.title('Retained samples by split'); save('01_split_sizes')
    plt.figure(figsize=(8,4)); df.emotion.value_counts().reindex(LABELS).plot.bar(color='#2a9d8f'); plt.ylabel('Training samples'); plt.title('Emotion class distribution'); plt.xticks(rotation=20); save('02_class_distribution')
    plt.figure(figsize=(7,4)); plt.hist(df.words,bins=30,color='#527eaa'); plt.xlabel('Tokens'); plt.ylabel('Training samples'); plt.title('Text length distribution'); save('03_length_histogram')
    plt.figure(figsize=(9,4)); plt.boxplot([df.loc[df.emotion==c,'words'] for c in LABELS]); plt.xticks(range(1,7),LABELS); plt.ylabel('Tokens'); plt.title('Text length by emotion'); save('04_lengths_by_emotion')
    count=Counter(w for t in df.text for w in tokenize(t)); common=count.most_common(15)[::-1]
    plt.figure(figsize=(8,5)); plt.barh([w for w,n in common],[n for w,n in common],color='#2a9d8f'); plt.xlabel('Occurrences');plt.title('Most frequent training tokens'); save('05_top_words')
    stats={'training_samples':len(df),'class_counts':df.emotion.value_counts().to_dict(),'median_tokens':float(df.words.median()),'p95_tokens':float(df.words.quantile(.95))}
    from .preprocessing import write_json
    write_json(out/'summary.json',stats); return stats
