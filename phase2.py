import pandas as pd
import numpy as np
import torch
import torch.nn as nn
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
from student_project import RandomForest, train_gb_pipeline
from sklearn.feature_selection import mutual_info_classif


def load_data():
    df = pd.read_csv("datasets/student-mat.csv", sep=";")
    return df


def prepare_data(df):
    risk = []

    for grade in df["G3"]:
        if grade < 10:
            risk.append(1)
        else:
            risk.append(0)
    cols = ["G1", "G2", "G3"]
    feat = df.drop(columns=cols)
    return feat, risk
    


def split_data(X, y):
    return train_test_split(X, y, test_size=0.3, random_state=42)




def encode_data(X_train, X_test):

    train = pd.get_dummies(X_train, dtype=float)
    test = pd.get_dummies(X_test, dtype=float)
    test = test.reindex(columns=train.columns, fill_value=0)
    return train, test


def select_features(X_train, X_test, y_train, k):

    scores = mutual_info_classif(X_train, y_train, discrete_features=True, random_state=42)
    cols = np.argsort(scores)[-k:]
    train = X_train.iloc[:, cols]
    test = X_test.iloc[:, cols]
    print("Initial features:"+ str(X_train.shape[1]))
    print("Selected features:"+ str(len(cols)))
    print("Feature names:" + str(list(X_train.columns[cols])))
    return train, test


def scale_data(X_train, X_test):

    scaler = MinMaxScaler()
    normalized_train = scaler.fit_transform(X_train)
    normalized_test = scaler.transform(X_test)
    return normalized_train, normalized_test




def prepare_feat(X, y):

    X = torch.tensor(X, dtype=torch.float32)
    y = torch.tensor(y, dtype=torch.float32)
    y = y.reshape(-1, 1)
    return X, y


def evaluate(y_test, pred, prob):

    acc = accuracy_score(y_test, pred)
    f1 = f1_score(y_test, pred)
    auc = roc_auc_score(y_test, prob)
    print("Accuracy: "+ str(acc))
    print("F1: "+ str(f1))
    print("ROC-AUC: "+ str(auc))


def baseline_gb(X_train, X_test, y_train, y_test):

    model = train_gb_pipeline(X_train, y_train)
    pred = model.predict(X_test)
    prob = model.predict_proba(X_test)[:, 1]
    print("Gradient Boosting")
    evaluate(y_test, pred, prob)


def baseline_rf(X_train, X_test, y_train, y_test):

    mod = RandomForest(n_estimators=10, max_depth=4)
    mod.fit(X_train, y_train)
    pred = mod.predict(X_test)
    res = []

    for i in range(len(mod.trees)):
        tree = mod.trees[i]
        cols = mod.features[i]
        feat = X_test[:, cols]
        res.append(tree.predict(feat))

    prob = np.mean(res, axis=0)

    print("Random Forest")

    evaluate(y_test, pred, prob)



class MultiLayerPerceptron(nn.Module):

    def __init__(self, inputs, hidden):
        super().__init__()

        self.relu = nn.ReLU()
        self.layer1 = nn.Linear(inputs, hidden)
        self.layer2 = nn.Linear(hidden, hidden)
        self.layer3 = nn.Linear(hidden, 1)
        


    def forward(self, x):
        x = self.layer1(x)
        x = self.relu(x)
        x = self.layer2(x)
        x = self.relu(x)
        x = self.layer3(x)
        return x



class MultiLayerPerceptronDropout(nn.Module):

    def __init__(self, inputs, hidden):
        super().__init__()

        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.2)
        self.layer1 = nn.Linear(inputs, hidden)
        self.layer2 = nn.Linear(hidden, hidden)
        self.layer3 = nn.Linear(hidden, 1)

        

    def forward(self, x):
        x = self.layer1(x)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.layer2(x)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.layer3(x)
        return x

def train_model(mod, X, y, loss_func, optim, epochs):
    mod.train()
    for i in range(epochs):
        optim.zero_grad()
        res = mod(X)
        loss = loss_func(res, y)
        loss.backward()
        optim.step()

def check_thresholds(y, prob):

    thresholds = [0.2, 0.3, 0.4, 0.5]

    for t in thresholds:
        pred = []
        for p in prob:
            if p >= t:
                pred.append(1)
            else:
                pred.append(0)

        print("Threshold:", t)
        print("Predicted at risk:", sum(pred))

        evaluate(y, pred, prob)


def test_model(mod, X, y):

    mod.eval()

    with torch.no_grad():

        res = mod(X)
        prob = torch.sigmoid(res)

    print("Minimum probability:", prob.min().item())
    print("Maximum probability:", prob.max().item())
    print("Average probability:", prob.mean().item())

    check_thresholds(y, prob)


def feature_experiment(X_train, X_test, y_train, y_test):

    counts = [10, 20, 30, 40, 56]

    hidden = 16
    epochs = 100
    lr = 0.001

    loss_func = nn.BCEWithLogitsLoss()

    for k in counts:

        print("Number of features:", k)

        if k == X_train.shape[1]:
            train = X_train
            test = X_test
        else:
            train, test = select_features(X_train, X_test, y_train, k)

        train, test = scale_data(train, test)
        train_x, train_y = prepare_feat(train, y_train)
        test_x, test_y = prepare_feat(test, y_test)
        inputs = train_x.shape[1]

        print("MLP")
        torch.manual_seed(42)
        mod = MultiLayerPerceptron(inputs, hidden)
        optim = torch.optim.Adam(mod.parameters(), lr=lr)
        train_model(mod, train_x, train_y, loss_func, optim, epochs)
        test_model(mod, test_x, test_y)
        
        print("MLP with Dropout")
        torch.manual_seed(42)

        mod2 = MultiLayerPerceptronDropout(inputs, hidden)
        optim = torch.optim.Adam(mod2.parameters(), lr=lr)
        train_model(mod2, train_x, train_y, loss_func, optim, epochs)
        test_model(mod2, test_x, test_y)



def main():
    torch.manual_seed(42)

    df = load_data()
    X, y = prepare_data(df)

    X_train, X_test, y_train, y_test = split_data(X, y)

    train, val, labels, val_labels = train_test_split(X_train, y_train, test_size=0.2, random_state=42)
    train, val = encode_data(train, val)
    feature_experiment(train, val, labels, val_labels)

    X_train, X_test = encode_data(X_train, X_test)
    

    baseline_gb(X_train, X_test, y_train, y_test)
    new_train, new_test = select_features(X_train, X_test, y_train, 20)
    X_train, X_test = scale_data(X_train, X_test)

    
    baseline_rf(X_train, X_test, y_train, y_test)

    train_x, train_y = prepare_feat(X_train, y_train)
    test_x, test_y = prepare_feat(X_test, y_test)

    inputs = train_x.shape[1]
    hidden = 16
    epochs = 100
    lr = 0.001

    loss_func = nn.BCEWithLogitsLoss()
    print("MLP")
    mod = MultiLayerPerceptron(inputs, hidden)
    optim = torch.optim.Adam(mod.parameters(), lr=lr)
    train_model(mod, train_x, train_y, loss_func, optim, epochs)
    test_model(mod, test_x, test_y)


    print("MLP with Dropout")
    mod2 = MultiLayerPerceptronDropout(inputs, hidden)
    optim = torch.optim.Adam(mod2.parameters(), lr=lr)
    train_model(mod2, train_x, train_y, loss_func, optim, epochs)
    test_model(mod2, test_x, test_y)



    print("After Feature Selection")
    new_train, new_test = scale_data(new_train, new_test)
    train_x, train_y = prepare_feat(new_train, y_train)
    test_x, test_y = prepare_feat(new_test, y_test)
    inputs = train_x.shape[1]

    print("MLP with Feature Selection")
    mod = MultiLayerPerceptron(inputs, hidden)
    optim = torch.optim.Adam(mod.parameters(), lr=lr)
    train_model(mod, train_x, train_y, loss_func, optim, epochs)
    test_model(mod, test_x, test_y)

    print("MLP Dropout with Feature Selection")
    mod2 = MultiLayerPerceptronDropout(inputs, hidden)
    optim = torch.optim.Adam(mod2.parameters(), lr=lr)
    train_model(mod2, train_x, train_y, loss_func, optim, epochs)
    test_model(mod2, test_x, test_y)




if __name__ == "__main__":
    main()