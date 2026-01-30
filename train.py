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


