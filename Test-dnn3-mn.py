# %%
import argparse
from sklearn.metrics import accuracy_score
from datetime import datetime


parser = argparse.ArgumentParser(description="Training NN with different precisions")
parser.add_argument(
    "-M",
    type=str,
    metavar="MethodType",
    choices=[
        "normal32",
        "normal16",
        "semiMul32",
        "semiMul16",
        "semiMul8",
        "semiMAC8",
    ],
    default="normal32",
    help="method type",
)
parser.add_argument(
    "-B", type=int, metavar="BatchSize", default=128, help="Batch size, default is 10"
)
parser.add_argument(
    "-E", type=int, metavar="EpochSize", default=30, help="Epoch size, default is 30"
)
parser.add_argument(
    "-lr",
    type=float,
    metavar="LearningRate",
    default=2**-4,
    help="learning rate, default is 0.1",
)

args, unknown = parser.parse_known_args()

print("input args:")
print(args)

import numpy as np
import cupy as cp

import libs.NN as NN

NN.method_type = args.M
# NN.method_type = "normal32"
# NN.method_type = "normal16"
# NN.method_type = "semiMul32"
# NN.method_type = "semiMul16"
# NN.method_type = "semiMul8"
NN.method_type = "semiMAC8"

if NN.method_type in ("normal32", "semiMul32"):
    NN.data_type = cp.float32
elif NN.method_type in ("normal16", "semiMul16", "semiMul8", "semiMAC8"):
    NN.data_type = cp.float16
else:
    raise RuntimeError("> Only 16 or 32 bit floating point is supported by cupy")


NN.init()

batch_size = args.B
epoch_size = args.E
lr = args.lr

# %%
import libs.UTIL as util  # util should be loaded after NN.init() to use the correct data_type

# tr_x, tr_y, ts_x, ts_y = util.load_torchFashionMnist()
tr_x, tr_y, ts_x, ts_y = util.load_torchMnist()

# %%

### comment out last layer sigmoid if using CEL
# loss = NN.MSEloss(10)
# loss = NN.CrossEntropyloss()
loss = NN.SparseMaxloss()
l1_size = 800
l2_size = 300

# %%
sequential = [
    NN.Linear(batch_size, 784, l1_size),
    NN.Sigmoid(batch_size, l1_size),
    NN.Linear(batch_size, l1_size, l2_size),
    NN.Sigmoid(batch_size, l2_size),
    NN.Linear(batch_size, l2_size, 10),
    # NN.Sigmoid(batch_size, 10),
]


# %%
def Eval(ts_y, ts_x):
    def predict(X):
        total = cp.zeros((X.shape[0], 10), dtype=NN.data_type)
        for i in range(X.shape[0] // batch_size):
            X0 = X[i * batch_size : (i + 1) * batch_size]
            for Layer in sequential:
                X0 = Layer.Forward(X0)
            total[i * batch_size : (i + 1) * batch_size] = X0
        return total

    pd = predict(ts_x)
    pdinx = pd.get().argmax(axis=1)
    return f"Accuracy_score: {accuracy_score(ts_y, pdinx):.4f}"


# %%
start_time = datetime.now()
print("[INFO]  Train started!\t", start_time)

for ep in range(epoch_size):
    for i in range(tr_x.shape[0] // batch_size):
        X = tr_x[i * batch_size : (i + 1) * batch_size]
        Y = tr_y[i * batch_size : (i + 1) * batch_size]

        for Layer in sequential:
            X = Layer.Forward(X)

        dY = loss.Backward(X, Y)

        for Layer in reversed(sequential):
            dY = Layer.Backward(dY)

        for Layer in sequential:
            Layer.Update(lr=lr)

    if ep % 1 == 0:
        print(f"[{ep:02}] -> {Eval(ts_y,ts_x)} / max mini-batch loss: {loss():.4f}")
    if ep % 12 == 11:
        lr *= 2

    for Layer in sequential:
        if isinstance(Layer, NN.Linear):
            print(f"\tdW: {Layer.maxdW:.4f} dB: {Layer.maxdB:.4f}")
            Layer.maxdW = 0.0
            Layer.maxdB = 0.0

time_elapsed = datetime.now() - start_time
print("[INFO]  Train finished!\t", datetime.now(), "\t Run time: ", time_elapsed)

# %%
