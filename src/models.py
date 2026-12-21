"""Comparable recurrent and convolutional architectures."""
from .config import EMBEDDING, MAX_LENGTH, BATCH_SIZE, LEARNING_RATE

def baseline_configs():
    return [dict(id=f'E{i+1:02}',architecture=a,units=64,dropout=.2,learning_rate=LEARNING_RATE,batch_size=BATCH_SIZE) for i,a in enumerate(('SimpleRNN','LSTM','GRU','CNN'))]

def tuning_configs(best):
    return [dict(best,id='E05',units=128),dict(best,id='E06',dropout=.4),dict(best,id='E07',learning_rate=.0005),dict(best,id='E08',batch_size=32)]

def build_model(cfg, vocab_size, length=MAX_LENGTH):
    import tensorflow as tf
    L=tf.keras.layers
    inputs=L.Input((length,),dtype='int32')
    a=cfg['architecture']; x=L.Embedding(vocab_size,EMBEDDING,mask_zero=a!='CNN')(inputs)
    if a=='CNN':
        x=L.Conv1D(cfg['units'],3,activation='relu',padding='same')(x); x=L.GlobalMaxPooling1D()(x)
    else:
        x=getattr(L,a)(cfg['units'])(x)
    x=L.Dropout(cfg['dropout'])(x); outputs=L.Dense(6,activation='softmax')(x)
    model=tf.keras.Model(inputs,outputs,name=cfg['id']+'_'+a)
    model.compile(optimizer=tf.keras.optimizers.Adam(cfg['learning_rate']),loss='sparse_categorical_crossentropy',metrics=['accuracy'])
    return model
