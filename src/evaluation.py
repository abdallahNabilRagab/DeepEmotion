"""Classification metrics and final held-out report."""
import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, classification_report, confusion_matrix, ConfusionMatrixDisplay
from .config import LABELS, RESULTS

def metrics(y, probs):
    pred=np.argmax(probs,axis=1)
    p,r,f,_=precision_recall_fscore_support(y,pred,labels=list(range(len(LABELS))),average='macro',zero_division=0)
    return {'accuracy':float(accuracy_score(y,pred)),'macro_precision':float(p),'macro_recall':float(r),'macro_f1':float(f)}

def final_report(y, probs, texts):
    import pandas as pd
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    pred=np.argmax(probs,axis=1)
    RESULTS.mkdir(exist_ok=True)
    pd.DataFrame(classification_report(y,pred,labels=list(range(len(LABELS))),target_names=LABELS,output_dict=True,zero_division=0)).T.to_csv(RESULTS/'test_classification_report.csv')
    pd.DataFrame({'text':texts,'actual':[LABELS[i] for i in y],'predicted':[LABELS[i] for i in pred],'score':probs.max(axis=1)}).loc[np.asarray(y)!=pred].to_csv(RESULTS/'test_errors.csv',index=False)
    fig,ax=plt.subplots(figsize=(8,6)); ConfusionMatrixDisplay(confusion_matrix(y,pred,labels=list(range(len(LABELS)))),display_labels=LABELS).plot(ax=ax,cmap='Blues',xticks_rotation=30,colorbar=False); fig.tight_layout(); fig.savefig(RESULTS/'test_confusion_matrix.png',dpi=180);plt.close(fig)
    return metrics(y,probs)
