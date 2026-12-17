from pathlib import Path
import matplotlib.pyplot as plt

folder = Path(__file__).parent


def graph(x, mlp, dropout, title, xlabel, ylabel, file):
    plt.plot(x, mlp, "o-")
    plt.plot(x, dropout, "s--")
    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.savefig(folder / file)
    plt.close()


# Recorded validation results. Solid = MLP, dashed = MLP with dropout.
features = [10, 20, 30, 40, 56]

mlp = [0.4286, 0.5455, 0.4186, 0.4286, 0.4545]
dropout = [0.4286, 0.5532, 0.4898, 0.4186, 0.5217]
graph(features, mlp, dropout, "Validation F1 at threshold 0.3",
      "Number of features", "F1 score", "validation_f1.png")

mlp = [0.5848, 0.6155, 0.5585, 0.5409, 0.5980]
dropout = [0.5731, 0.5950, 0.5453, 0.5424, 0.5746]
graph(features, mlp, dropout, "Validation ROC-AUC",
      "Number of features", "ROC-AUC", "validation_auc.png")

thresholds = [0.2, 0.3, 0.4, 0.5]
mlp = [0.4571, 0.5455, 0.2222, 0.1053]
dropout = [0.4722, 0.5532, 0.1739, 0.0]
graph(thresholds, mlp, dropout, "Validation F1 with 20 features",
      "Threshold", "F1 score", "thresholds.png")
