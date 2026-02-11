import unittest
import train as t
import numpy as np
import pandas as pd


class Checks(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.a, cls.b, cls.sample = t.load()
        cls.out = pd.read_csv("submission.csv")
        cls.scores = pd.read_csv("scores.csv", index_col=0)

    def test_schema(self):
        self.assertTrue(self.sample.columns.equals(self.out.columns))

    def test_order(self):
        self.assertTrue(self.sample.iloc[:,0].equals(self.out.iloc[:,0]))

    def test_complete(self):
        self.assertTrue(not self.out.isna().any().any())

    def test_finite_predictions(self):
        self.assertTrue(np.isfinite(self.out.iloc[:,1:]).all().all())

    def test_finite_scores(self):
        self.assertTrue(np.isfinite(self.scores).all().all())

    def test_distinct_models(self):
        self.assertTrue(self.scores.index.is_unique)

    def test_coverage(self):
        self.assertTrue(len(self.sample)>0 and len(self.a)>0)

    def test_multiple_candidates(self):
        self.assertTrue(len(self.scores)>=4)

    def test_fold_count(self):
        self.assertTrue(len(list(t.partitions(self.a)))==5)

    def test_validation_coverage(self):
        self.assertTrue(sorted(np.concatenate([j for i,j in t.partitions(self.a)]))==list(range(len(self.a))))

    def test_test_size(self):
        self.assertTrue(len(self.b)==len(self.sample))

    def test_string_split(self):
        self.assertTrue(all(set(self.a.Smiles.iloc[i]).isdisjoint(self.a.Smiles.iloc[j]) for i,j in t.partitions(self.a)))

    def test_id_split(self):
        self.assertTrue(all(set(self.a[t.KEY].iloc[i]).isdisjoint(self.a[t.KEY].iloc[j]) for i,j in t.partitions(self.a)))

    def test_case(self):
        self.assertTrue(not t.vectorize(2,4).lowercase)

    def test_error_scale(self):
        self.assertTrue((self.scores.rmse>=0).all())

    def test_labels(self):
        self.assertTrue(t.TARGET not in self.b)
