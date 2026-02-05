import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import Ridge
from sklearn.model_selection import GroupKFold
from sklearn.metrics import r2_score, mean_squared_error
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components

KEY = "Molecule ChEMBL ID"
TARGET = "pChEMBL Value"


def load():
    return [pd.read_csv("data/"+f+".csv") for f in ("train","test","sample_submissiion")]


def groups(frame):
    a = pd.factorize(frame[KEY])[0]
    b = pd.factorize(frame.Smiles)[0] + a.max()+1
    graph = coo_matrix((np.ones(len(a)), (a,b)), shape=(b.max()+1,)*2)
    return connected_components(graph, directed=False)[1][a]


def partitions(frame):
    return GroupKFold(5).split(frame, groups=groups(frame))


def vectorize(low, high):
    return TfidfVectorizer(analyzer="char", lowercase=False, ngram_range=(low,high), sublinear_tf=True)


def estimate(a, b, low, high, alpha):
    vector = vectorize(low, high)
    x = vector.fit_transform(a.Smiles)
    model = Ridge(alpha=alpha,solver="lsqr")
    return model.fit(x,a[TARGET]).predict(vector.transform(b.Smiles))


def candidates(a,b):
    short = estimate(a,b,2,4,1)
    long = estimate(a,b,3,7,.1)
    return pd.DataFrame(dict(mean=a[TARGET].mean(),short=short,long=long,blend=.25*short+.75*long), index=b.index)


def validate(frame):
    return pd.concat([candidates(frame.iloc[i],frame.iloc[j]) for i,j in partitions(frame)]).sort_index()


def summarize(y, predictions):
    return pd.DataFrame({name:dict(r2=r2_score(y,p),rmse=np.sqrt(mean_squared_error(y,p)))
                         for name,p in predictions.items()}).T


def export(sample, test, predictions):
    assert test[KEY].equals(sample[KEY]) and np.isfinite(predictions).all()
    sample[TARGET] = predictions
    sample.to_csv("submission.csv",index=False)


def main():
    train,test,sample = load()
    scores = summarize(train[TARGET],validate(train))
    scores.to_csv("scores.csv")
    export(sample,test,candidates(train,test)[scores.r2.idxmax()])


if __name__ == "__main__":
    main()
