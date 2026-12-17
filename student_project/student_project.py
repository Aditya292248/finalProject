# student_project/student_project.py
"""
Student starter (broken by design) for CS4100/5100 Phase 1.
This file is intentionally TODO-heavy. Students must implement the functions
below to pass the tests.

Design goals:
- Clear error messages (NotImplementedError) instead of silent wrong types.
- Helpful guidance in docstrings about expected behavior.
- Safe to import (no heavy compute at import time).
"""

from pathlib import Path
import os
import pandas as pd
import numpy as np
from collections import Counter


from sklearn.compose import ColumnTransformer
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler


# -------------------------
# Section A: Data Loading
# -------------------------



PATHS = [
    "student-mat-mini.csv",
    "datasets/student-mat-mini.csv",
    "datasets/student-mat.csv",
    "student-mat.csv"
]



def load_data(path=None):
    """
    Load the student dataset.

    Behavior expected by autograder / tests:
    - If path is None:
        prefer "student-mat-mini.csv" in repo root (fast), else
        prefer "datasets/student-mat-mini.csv", else
        fall back to "datasets/student-mat.csv" or "student-mat.csv".
    - Return: pandas.DataFrame

    NOTE TO STUDENTS: Implement this to read CSV using the correct separator
    (UCI full dataset uses ';'). If you don't have the full dataset locally,
    run the provided generator script to create the mini CSV.

    Currently this function is left as a TODO for you to implement.
    """
    # Helpful explicit error rather than returning None
    # Students should implement the loading logic described above.
    
    if path is not None:
        return pd.read_csv(path)

    for file in PATHS:
        if os.path.isfile(file):
            return pd.read_csv(file)

    print("Dataset not found")


    


# -------------------------
# Section B: Exploratory / Preprocessing helpers
# -------------------------
def summary_stats():
    """
    Return a dictionary of summary statistics, e.g.:
        {"mean_G3": ..., "median_absences": ...}

    TODO: implement using load_data().
    """
    
    df = load_data()

    mean_grade = df["G3"].mean()
    med_absence = df["absences"].median()

    return {"mean_G3": mean_grade, "median_absences": med_absence}


def compute_correlations():
    """
    Compute and return a pandas DataFrame of correlations (df.corr()) for numeric columns.

    TODO: implement using load_data().
    """

    df = load_data()
    return df.corr(numeric_only=True)


def encode_data(df):

    df = pd.get_dummies(df, dtype=float)
    df = df.fillna(df.median())
    df = df.fillna(0)
    return df



def scale_data(df):
    scaler = MinMaxScaler()
    normalized_dt = scaler.fit_transform(df)
    return pd.DataFrame(normalized_dt, columns=df.columns)
    


def preprocess_data(df):
    """
    Preprocess the provided DataFrame and return a processed DataFrame ready for modeling.

    Expected contract (must meet autograder checks):
    - Create target column 'at_risk' as: (df['G3'] < 10).astype(int)
    - Drop grade columns (G1, G2, G3) from the feature matrix to avoid leakage
    - Encode categorical variables (one-hot or similar) so NO object dtypes remain
    - Impute missing values
    - Scale numeric columns to [0,1] range
    - Return a pandas DataFrame that includes 'at_risk' and only numeric columns otherwise

    NOTE: Tests assert target is exactly (G3 < 10) and will fail if you change it.
    """
    


    risk = []
    
    for grade in df["G3"]:
        if grade < 10:
            risk.append(1)
        else:
            risk.append(0)

    cols = ["G1", "G2", "G3", "at_risk"]

    feat = df.drop(columns=cols)
    feat = encode_data(feat)
    feat = scale_data(feat)
    feat["at_risk"] = risk

    return feat



# -------------------------
# Section B: Gradient Boosting Pipeline (Broken starter)
# -------------------------
def train_gb_pipeline(X_train=None, y_train=None):
    """
    Build and fit a sklearn Pipeline that includes:
      ("preprocessor", ColumnTransformer(...)) and ("classifier", GradientBoostingClassifier)

    - Must return a fitted sklearn-like pipeline with .predict() and preferably .predict_proba()
    - Tests expect a named step "preprocessor" to exist (if you return a Pipeline)

    TODO: implement. The starter returns an unfitted pipeline / raises if sklearn is missing.
    """
    try:
        from sklearn.pipeline import Pipeline
        from sklearn.ensemble import GradientBoostingClassifier
        from sklearn.compose import ColumnTransformer
        from sklearn.preprocessing import MinMaxScaler

    except Exception:
        raise NotImplementedError("sklearn not available in the environment; install dependencies.")

    # Intentionally bare-bones pipeline (not fitted) so students must build preprocessor + fit
    # The correct implementation should construct and include a named "preprocessor"
    # and call model.fit(X_train, y_train) before returning.
    
    scaler = MinMaxScaler()
    preprocessor = ColumnTransformer([("scale", scaler, slice(None))])
    classifier = GradientBoostingClassifier(max_depth=1, random_state=42)
    model = Pipeline([("preprocessor", preprocessor),("classifier", classifier)])
    model.fit(X_train, y_train)
    return model


# -------------------------
# Section C: Random Forest (From Scratch) skeleton
# -------------------------
class DecisionTree:
    def __init__(self, max_depth=None):
        """
        Simple DecisionTree skeleton. Students may implement any reasonable tree
        representation (tuple/dict/class with 'predict' method).
        """
        self.max_depth = max_depth
        self.tree = None

    def fit(self, X, y):
        """Student: implement recursive split building and store in self.tree"""

        X = np.asarray(X)
        y = np.asarray(y)
        self.tree = self.build_tree(X, y, 0)
        return self

    
    def predict(self, X):
        """Student: implement prediction traversal using self.tree"""
        
        X = np.asarray(X)
        pred = []
        for row in X:
            node = self.tree
            while node not in (0, 1):
                feat, t, l_tree, r_tree = node
                node = l_tree if row[feat] <= t else r_tree
            pred.append(node)
        return pred



    

    def gini(self, y):
        prob_1 = y.mean()
        prob_0 = 1 - prob_1
        s = (prob_0 ** 2 + prob_1 ** 2)
        impurity = 1 - s
        return impurity



    def build_tree(self, X, y, depth):

        mean = y.mean()
        if mean >= 0.5:
            i = 1
        else:
            i = 0

        if depth == self.max_depth:
            return i

        split = self.find_best_split(X, y)
        if split is None:
            return i

        feat, threshold, l, r = split
        l_tree = self.build_tree(X[l], y[l], depth + 1)
        r_tree = self.build_tree(X[r], y[r], depth + 1)
        return (feat, threshold, l_tree, r_tree)




    
    def find_improvement(self, y, l, r):

        parent_impurity = self.gini(y)

        l_weight = l.mean()
        r_weight = r.mean()

        l_impurity = self.gini(y[l])
        r_impurity = self.gini(y[r])

        weighted_impurity = (l_weight * l_impurity) + (r_weight * r_impurity)
        improvement = parent_impurity - weighted_impurity

        return improvement


    def find_best_split(self, X, y):

        maxx = 0
        split = None

        for feat in range(X.shape[1]):

            col = X[:, feat]
            uniqs = np.unique(col)
            thresholds = uniqs[:-1]

            for threshold in thresholds:

                l = col <= threshold
                r = col > threshold

                improvement = self.find_improvement(y, l, r)

                if improvement > maxx:

                    maxx = improvement
                    split = (feat, threshold, l, r)

        return split





class RandomForest:
    def __init__(self, n_estimators=10, max_depth=None, sample_size=None, random_state=42):
        """
        RandomForest skeleton (bagging). Students must implement fit/predict.
        The autograder expects:
         - fit(X, y): populates self.trees (list of DecisionTree instances)
         - predict(X): returns a list/array of labels (same length as X)
        """
        self.n_estimators = int(n_estimators)
        self.max_depth = max_depth
        self.sample_size = sample_size
        self.random_state = random_state
        self.trees = []

    def fit(self, X, y):
        """Student: implement bagging + DecisionTree training"""
        
        X = np.asarray(X)
        y = np.asarray(y)

        self.trees = []
        self.features = []
        self.generator = np.random.default_rng(self.random_state)

        for i in range(self.n_estimators):

            feat, labels, cols = self.sample_data(X, y)
            tree = DecisionTree(self.max_depth)
            tree.fit(feat, labels)
            self.trees.append(tree)
            self.features.append(cols)


    def sample_data(self, X, y):

        s = self.sample_size or len(y)
        n = X.shape[1]
        c = int(np.sqrt(n))
        rows = self.generator.choice(len(y), s)
        cols = self.generator.choice(n, c, replace=False)
        feat = X[rows][:, cols]
        labels = y[rows]
        return feat, labels, cols



        



    def predict(self, X):
        """Student: implement majority-vote across self.trees"""


        X = np.asarray(X)
        pred = []

        for i in range(len(self.trees)):
            tree = self.trees[i]
            cols = self.features[i]
            feat = X[:, cols]
            prediction = tree.predict(feat)
            pred.append(prediction)

        avg = np.mean(pred, axis=0)
        res = []
        for i in avg:
            if i >= 0.5:
                res.append(1)
            else:
                res.append(0)

        return res
