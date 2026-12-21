"""Train eight controlled experiments; cache complete experiments, select on validation only."""
import shutil
import time
import numpy as np
import pandas as pd
from .config import *
from .preprocessing import fit_vocab, encode, write_json, read_json, digest
from .models import baseline_configs, tuning_configs, build_model
from .evaluation import metrics, final_report

def train_project(frames,manifest,force=False):
    import tensorflow as tf
    ensure_dirs()
    vocab=fit_vocab(frames['train'].text.tolist())
    xtr=encode(frames['train'].text.tolist(),vocab); ytr=frames['train'].label.to_numpy()
    xv=encode(frames['validation'].text.tolist(),vocab); yv=frames['validation'].label.to_numpy()
    signature=digest(dict(version=PIPELINE_VERSION,data=manifest['fingerprint'],vocab=vocab,max_length=MAX_LENGTH,embedding=EMBEDDING,seed=SEED,epochs=EPOCHS,patience=PATIENCE,tf=tf.__version__))[:16]
    root=ARTIFACTS/'runs'/signature; root.mkdir(parents=True,exist_ok=True)
    def run(cfg):
        folder=root/(cfg['id']+'_'+digest(cfg)[:12]); folder.mkdir(exist_ok=True)
        result=folder/'result.json'; ckpt=folder/'best.keras'; history_path=folder/'history.csv'
        if not force and result.exists() and ckpt.exists() and history_path.exists():
            print('[RESTORED]',cfg['id'],cfg['architecture']); return read_json(result),ckpt,history_path
        if result.exists(): result.unlink()
        tf.keras.backend.clear_session(); tf.keras.utils.set_random_seed(SEED)
        model=build_model(cfg,len(vocab)+2)
        print('\n',cfg); model.summary()
        start=time.perf_counter()
        callbacks=[tf.keras.callbacks.ModelCheckpoint(str(ckpt),monitor='val_loss',save_best_only=True),tf.keras.callbacks.EarlyStopping(monitor='val_loss',patience=PATIENCE)]
        h=model.fit(xtr,ytr,validation_data=(xv,yv),epochs=EPOCHS,batch_size=cfg['batch_size'],callbacks=callbacks,verbose=1)
        history=pd.DataFrame(h.history); history.index+=1;history.index.name='epoch';history.to_csv(history_path)
        model=tf.keras.models.load_model(ckpt,compile=False)
        row=dict(cfg,**metrics(yv,model.predict(xv,verbose=0)),best_epoch=int(history.val_loss.idxmin()),epochs_run=len(history),parameters=int(model.count_params()),seconds=round(time.perf_counter()-start,2))
        write_json(result,row);return row,ckpt,history_path
    def best_entry(entries): return sorted(entries,key=lambda e:(-e[0]['macro_f1'],-e[0]['accuracy'],e[0]['id']))[0]
    entries=[run(c) for c in baseline_configs()]
    best_baseline=best_entry(entries)[0]
    entries += [run(c) for c in tuning_configs({k:best_baseline[k] for k in ('id','architecture','units','dropout','learning_rate','batch_size')})]
    winner,checkpoint,_=best_entry(entries)
    table=pd.DataFrame([e[0] for e in entries]).sort_values(['macro_f1','accuracy','id'],ascending=[False,False,True]);table.to_csv(RESULTS/'validation_comparison.csv',index=False)
    print(table.to_string(index=False))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    fig,ax=plt.subplots(figsize=(10,5));table.set_index('id')[['accuracy','macro_f1']].plot.bar(ax=ax,ylim=(0,1));ax.set_ylabel('Validation score');fig.tight_layout();fig.savefig(RESULTS/'validation_comparison.png',dpi=180);plt.close(fig)
    fig,axes=plt.subplots(2,4,figsize=(16,8),sharex=False)
    for ax,(row,_,hp) in zip(axes.flat,entries):
        history=pd.read_csv(hp);ax.plot(history.epoch,history.loss,label='Train');ax.plot(history.epoch,history.val_loss,label='Validation');ax.set_title(row['id']+' '+row['architecture']);ax.set_xlabel('Epoch');ax.legend(fontsize=8)
    fig.tight_layout();fig.savefig(RESULTS/'training_curves.png',dpi=180);plt.close(fig)
    # Lock selection before touching the held-out test set.
    selected=ARTIFACTS/'selected';selected.mkdir(exist_ok=True)
    shutil.copy2(checkpoint,selected/'model.keras')
    write_json(selected/'preprocessing.json',{'vocabulary':vocab,'max_length':MAX_LENGTH,'labels':LABELS,'pad_id':0,'oov_id':1,'pipeline_version':PIPELINE_VERSION})
    write_json(selected/'selection.json',{'selected':winner,'baseline_winner':best_baseline['id'],'criterion':'highest validation macro-F1, then accuracy, then ID','data_fingerprint':manifest['fingerprint'],'run_signature':signature})
    test=evaluate_selected(frames,manifest)
    base=entries[0][0]
    summary=f"Selected {winner['id']} ({winner['architecture']}) by validation macro-F1 {winner['macro_f1']:.4f}. Its held-out test macro-F1 is {test['macro_f1']:.4f} and accuracy {test['accuracy']:.4f}. Validation macro-F1 change versus SimpleRNN: {winner['macro_f1']-base['macro_f1']:+.4f}. Review the class-specific report and error examples; text emotion classification does not infer a person's actual mental state."
    (RESULTS/'summary.txt').write_text(summary,encoding='utf-8');print(summary)
    return table,test

def evaluate_selected(frames,manifest):
    import tensorflow as tf
    selected=ARTIFACTS/'selected';meta=read_json(selected/'selection.json');prep=read_json(selected/'preprocessing.json')
    if meta['data_fingerprint']!=manifest['fingerprint']:raise RuntimeError('Dataset fingerprint mismatch; retrain first')
    model=tf.keras.models.load_model(selected/'model.keras',compile=False)
    df=frames['test'];x=encode(df.text.tolist(),prep['vocabulary'],prep['max_length'])
    scores=model.predict(x,verbose=0);result=final_report(df.label.to_numpy(),scores,df.text.tolist());write_json(RESULTS/'test_metrics.json',result);print('Held-out test:',result);return result
