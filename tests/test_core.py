import unittest
import numpy as np
import pandas as pd
from src.preprocessing import tokenize, fit_vocab, encode, digest
from src.data import clean_splits
from src.evaluation import metrics
from src.models import baseline_configs,tuning_configs

class CoreTests(unittest.TestCase):
    def test_tokenization(self):
        self.assertEqual(tokenize('I don’t feel good!'),['i',"don't",'feel','good'])
        self.assertEqual(tokenize('Hi @name https://example.com'),['hi','usertoken','urltoken'])
    def test_encoding(self):
        v=fit_vocab(['hello hello world'])
        self.assertEqual(v['hello'],2)
        np.testing.assert_array_equal(encode(['hello unknown'],v,4),[[2,1,0,0]])
    def test_truncate(self):
        self.assertEqual(encode(['a b c'],fit_vocab(['a b c']),2).shape,(1,2))
    def test_split_disjoint(self):
        raw={split:pd.DataFrame({'text':[f'{split} class {i}' for i in range(6)],'label':list(range(6))}) for split in ['train','validation','test']}
        raw['validation']=pd.concat([raw['validation'],raw['train'].iloc[:1]],ignore_index=True)
        out,audit=clean_splits(raw);self.assertEqual(len(out['validation']),6);self.assertEqual(audit[1]['cross_split_overlap'],1)
    def test_metrics(self):
        self.assertEqual(metrics(np.arange(6),np.eye(6))['macro_f1'],1.)
    def test_configs(self):
        baseline=baseline_configs();self.assertEqual(len({r['architecture'] for r in baseline}),4);self.assertEqual(len(tuning_configs(baseline[0])),4)
    def test_digest(self):self.assertEqual(digest({'a':1,'b':2}),digest({'b':2,'a':1}))

if __name__=='__main__':unittest.main()
