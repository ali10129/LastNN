from sklearn.metrics import accuracy_score
import cupy as cp
import libs.NN as NN

import plotext as plt

import sys

x, y = [], []
plot_height = 20


def PLOT_ACCURACY(accuracy_score):
    global x, y, plot_height
    plt.plotsize(plt.terminal_width(), plot_height)
    plt.title("Accuracy-Score")

    x.append(len(x) + 1)  # Use len(x) + 1 to get the next epoch number
    y.append(accuracy_score * 100)
    # print(x, y)
    plt.clear_data()
    plt.plot(x, y, marker="braille", color="red")
    for j in range(len(x)):
        plt.text(
            f"{y[j]:.2f}",
            x=x[j],
            y=y[j] + ((j + 1) % 2) * 4 - 2,
            alignment="right",
            color="blue",
        )
    # plt.scatter(x, y, marker="braille", color="red")

    plt.ylim(min(y), 100)
    plt.xlim(0, len(x) + 1)
    plt.xlabel("Epochs")
    plt.show()

    # Move cursor up to overwrite the same area
    sys.stdout.write(f"\033[{(plot_height)}A")
    sys.stdout.flush()


def EVALUATE(ts_y, ts_x, sequential, batch_size, outsize=10):
    def predict(X):
        total = cp.zeros((X.shape[0], outsize), dtype=NN.data_type)
        for i in range(X.shape[0] // batch_size):
            X0 = X[i * batch_size : (i + 1) * batch_size]
            for Layer in sequential:
                X0 = Layer.Forward(X0)
            total[i * batch_size : (i + 1) * batch_size] = X0
        return total

    pd = predict(ts_x)
    pdinx = pd.get().argmax(axis=1)
    return accuracy_score(ts_y, pdinx)
