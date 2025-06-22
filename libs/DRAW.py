from sklearn.metrics import accuracy_score
import cupy as cp
import libs.NN as NN

import plotext as plt

import sys

x, y = [], []

# Set fixed plot size
plot_width = 60
plot_height = 20
plt.plotsize(plt.terminal_width(), plot_height)
plt.title("In-Place Terminal Plot")
plt.ylim(0, 12)

# Reserve lines: +5 is padding for title/axes
lines_to_clear = plot_height


def PLOT_ACCURACY(accuracy_score):
    global x, y
    x.append(len(x) + 1)  # Use len(x) + 1 to get the next epoch number
    y.append(accuracy_score)

    plt.clear_data()
    plt.plot(x, y, marker="braille", color="red")
    for j in range(len(x)):
        plt.text(f"{y[j]:.2f}", x=x[j], y=y[j] + 1, alignment="right", color="blue")
    # plt.scatter(x, y, marker="braille", color="red")

    # plt.text(f"{y[-1]:.2f}", x=x[-1], y=y[-1], alignment="right", color="blue")
    plt.ylim(0, 100)
    plt.xlim(min(y), 100)
    plt.xlabel("epochs")
    plt.ylabel("accuracy-score")
    plt.show()

    # Move cursor up to overwrite the same area
    sys.stdout.write(f"\033[{lines_to_clear}A")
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
