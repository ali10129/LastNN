import cupy as cp
import cupyx

import libs.semiMul as semiMul

__nvcc_options = ("--std=c++11",)
rng = cp.random.default_rng(1)

TILE_DIM = 16  # need to be changed in *.cu files as well
ITALIC = "\033[3m"
RED = "\033[31m"
RESET = "\033[0m"

##############################################################################
global method_type
method_type = "normal32"

global data_type
data_type = cp.float32


def type_checker(*args):
    for arg in args:
        if arg.dtype != data_type:
            raise TypeError(
                f"Argument with dtype {arg.dtype} does not match required {data_type}."
            )


def init():
    global iDOTmm, iHADmm, iHADsm, iADDmm, iADDmv, iADDvm, iReduceM, iAddM
    if method_type in ("normal32", "normal16"):
        print(
            f"\n*** {method_type} ({data_type.__name__}) MULTIPLICATION METHOD  ***\n"
        )

        def iDOTmm(A, B, Out):
            type_checker(A, B)
            cp.dot(A, B, out=Out)
            type_checker(Out)

        def iHADmm(A, B, Out):
            type_checker(A, B)
            cp.multiply(A, B, out=Out)
            type_checker(Out)

        def iADDmm(A, B, Out):
            type_checker(A, B)
            cp.add(A, B, out=Out)
            type_checker(Out)

        def iADDmv(A, B, Out):
            type_checker(A, B)
            cp.add(A, B, out=Out)
            type_checker(Out)

        def iADDvm(A, B, Out):
            type_checker(A, B)
            cp.add(A, B, out=Out)
            type_checker(Out)

        def iHADsm(scalar, A, Out):
            type_checker(scalar, A)
            cp.multiply(scalar, A, out=Out)
            type_checker(Out)

    elif method_type in ("semiMul32", "semiMul16", "semiMul8"):
        dtype_map = {
            "semiMul32": ("FP32", semiMul.semiMul32),
            "semiMul16": ("FP16", semiMul.semiMul16),
            "semiMul8": ("FP8", semiMul.semiMul8),
        }

        dtype_label, code_obj = dtype_map[method_type]
        print(f"\n********* semiMUL METHOD ({dtype_label}) *******\n")

        kers = ["semiMAC", "semiHadamard", "semiHadamardScalar"]
        raw_mod = cp.RawModule(
            code=code_obj,
            name_expressions=kers,
            options=__nvcc_options,
        )
        semiMAC = raw_mod.get_function("semiMAC")
        semiHadamard = raw_mod.get_function("semiHadamard")
        semiHadamardScalar = raw_mod.get_function("semiHadamardScalar")

        def iDOTmm(A, W, xOut):
            type_checker(A, W)
            m = A.shape[0]
            k = A.shape[1]
            n = W.shape[1]
            DimGrid = ((n - 1) // TILE_DIM + 1, (m - 1) // TILE_DIM + 1, 1)
            DimBlock = (TILE_DIM, TILE_DIM, 1)
            semiMAC(DimGrid, DimBlock, (A, W, xOut, m, k, n))
            type_checker(xOut)

        def iHADmm(A, B, xOut):
            type_checker(A, B)
            assert len(A.shape) == 2
            H, W = A.shape
            DimGrid = (((W - 1) // TILE_DIM) + 1, ((H - 1) // TILE_DIM) + 1, 1)
            DimBlock = (TILE_DIM, TILE_DIM, 1)
            semiHadamard(DimGrid, DimBlock, (A, B, xOut, H, W))
            type_checker(xOut)

        def iADDmm(A, B, Out):
            type_checker(A, B)
            cp.add(A, B, out=Out)
            type_checker(Out)

        def iADDmv(A, B, Out):
            type_checker(A, B)
            cp.add(A, B, out=Out)
            type_checker(Out)

        def iADDvm(A, B, Out):
            type_checker(A, B)
            cp.add(A, B, out=Out)
            type_checker(Out)

        def iHADsm(scalar, A, xOut):
            type_checker(scalar, A)
            assert len(A.shape) == 2
            H, W = A.shape
            DimGrid = (((W - 1) // TILE_DIM) + 1, ((H - 1) // TILE_DIM) + 1, 1)
            DimBlock = (TILE_DIM, TILE_DIM, 1)
            semiHadamardScalar(DimGrid, DimBlock, (data_type(scalar), A, xOut, H, W))
            type_checker(xOut)

    elif method_type in ("semiMAC8"):
        dtype_map = {
            "semiMAC8": ("FP8+", semiMul.semiMAC8),
        }

        dtype_label, code_obj = dtype_map[method_type]
        print(f"\n********* {RED}semiMAC8{RESET} METHOD ({dtype_label}) *******\n")

        kers = [
            "semiMAC",
            "semiHadamard",
            "semiHadamardScalar",
            "semiAddmm",
            "semiAddmv",
            "semiAddvm",
        ]
        raw_mod = cp.RawModule(
            code=code_obj,
            name_expressions=kers,
            options=__nvcc_options,
        )
        semiMAC = raw_mod.get_function("semiMAC")
        semiHadamard = raw_mod.get_function("semiHadamard")
        semiHadamardScalar = raw_mod.get_function("semiHadamardScalar")
        semiAdditionMM = raw_mod.get_function("semiAddmm")
        semiAdditionMV = raw_mod.get_function("semiAddmv")
        semiAdditionVM = raw_mod.get_function("semiAddvm")
        semiReduceCol = raw_mod.get_function("reduceByColumn")
        semiReduceRow = raw_mod.get_function("reduceByRow")
        semiAddMatrixWithBroadcast = raw_mod.get_function("addMatrixWithBroadcast")

        def iDOTmm(A, W, xOut):
            type_checker(A, W)
            m = A.shape[0]
            k = A.shape[1]
            n = W.shape[1]
            DimGrid = ((n - 1) // TILE_DIM + 1, (m - 1) // TILE_DIM + 1, 1)
            DimBlock = (TILE_DIM, TILE_DIM, 1)
            semiMAC(DimGrid, DimBlock, (A, W, xOut, m, k, n))
            type_checker(xOut)

        def iHADmm(A, B, xOut):
            type_checker(A, B)
            assert len(A.shape) == 2
            H, W = A.shape
            DimGrid = (((W - 1) // TILE_DIM) + 1, ((H - 1) // TILE_DIM) + 1, 1)
            DimBlock = (TILE_DIM, TILE_DIM, 1)
            semiHadamard(DimGrid, DimBlock, (A, B, xOut, H, W))
            type_checker(xOut)

        def iADDmm(A, B, Out):
            type_checker(A, B)
            if len(A.shape) == 2:
                H, W = A.shape
            elif len(A.shape) == 4:
                H = A.shape[0]
                W = A.shape[1] * A.shape[2] * A.shape[3]
            else:
                raise RuntimeError(f"wrong shape for A {A.shape}")

            DimGrid = (((W - 1) // TILE_DIM) + 1, ((H - 1) // TILE_DIM) + 1, 1)
            DimBlock = (TILE_DIM, TILE_DIM, 1)
            semiAdditionMM(DimGrid, DimBlock, (A, B, Out, H, W))
            type_checker(Out)

        def iADDmv(A, B, Out):
            type_checker(A, B)
            assert len(A.shape) == 2
            assert len(B.shape) == 2
            assert B.shape[0] == 1
            H, W = A.shape
            DimGrid = (((W - 1) // TILE_DIM) + 1, ((H - 1) // TILE_DIM) + 1, 1)
            DimBlock = (TILE_DIM, TILE_DIM, 1)
            semiAdditionMV(DimGrid, DimBlock, (A, B, Out, H, W))
            type_checker(Out)

        def iADDvm(A, B, Out):
            type_checker(A, B)
            assert len(A.shape) == 2
            assert len(B.shape) == 2
            assert A.shape[1] == 1
            H, W = B.shape
            DimGrid = (((W - 1) // TILE_DIM) + 1, ((H - 1) // TILE_DIM) + 1, 1)
            DimBlock = (TILE_DIM, TILE_DIM, 1)
            semiAdditionVM(DimGrid, DimBlock, (A, B, Out, H, W))
            type_checker(Out)

        def iReduceM(oV, M):
            type_checker(M, oV)
            assert len(oV.shape) == 2
            assert len(M.shape) == 2
            assert oV.shape[0] == 1 or oV.shape[1] == 1
            H, W = M.shape
            if oV.shape[0] == 1:
                assert oV.shape[1] == W
                DimBlock = (TILE_DIM, 1, 1)
                DimGrid = (((oV.shape[1] - 1) // TILE_DIM) + 1, 1, 1)
                print("semiReduceCol", (DimBlock, DimGrid, H, W))
                semiReduceCol(DimGrid, DimBlock, (oV, M, H, W))
            elif oV.shape[1] == 1:
                assert oV.shape[0] == H
                DimBlock = (TILE_DIM, 1, 1)
                DimGrid = (((oV.shape[0] - 1) // TILE_DIM) + 1, 1, 1)
                print("semiReduceRow", (DimBlock, DimGrid, H, W))
                semiReduceRow(DimGrid, DimBlock, (oV, M, H, W))
            type_checker(oV)

        def iAddM(oM, V_or_M):
            type_checker(oM, V_or_M)
            assert len(V_or_M.shape) == 2
            assert len(oM.shape) == 2
            Hm, Wm = oM.shape
            Hv, Wv = V_or_M.shape
            if Hv == 1:
                assert Wm == Wv
            else:
                assert Hv == Hm
            
            if Wv == 1:
                assert Hv == Hm
            else:
                assert Wm == Wv
                
            DimBlock = (TILE_DIM, TILE_DIM, 1)
            DimGrid = (((Wm - 1) // TILE_DIM) + 1, ((Hm - 1) // TILE_DIM) + 1, 1)
            semiAddMatrixWithBroadcast(DimGrid, DimBlock, (oM, V_or_M, Hm, Wm, Hv, Wv))
            type_checker(oM)

        def iHADsm(scalar, A, xOut):
            type_checker(scalar, A)
            assert len(A.shape) == 2
            H, W = A.shape
            DimGrid = (((W - 1) // TILE_DIM) + 1, ((H - 1) // TILE_DIM) + 1, 1)
            DimBlock = (TILE_DIM, TILE_DIM, 1)
            semiHadamardScalar(DimGrid, DimBlock, (data_type(scalar), A, xOut, H, W))
            type_checker(xOut)


##############################################################################


def get_im2col_indices(x_shape, field_height, field_width, padding=1, stride=1):
    N, C, H, W = x_shape
    assert (H + 2 * padding - field_height) % stride == 0
    assert (W + 2 * padding - field_height) % stride == 0
    out_height = int((H + 2 * padding - field_height) / stride + 1)
    out_width = int((W + 2 * padding - field_width) / stride + 1)

    i0 = cp.repeat(cp.arange(field_height), field_width)
    i0 = cp.tile(i0, C)
    i1 = stride * cp.repeat(cp.arange(out_height), out_width)
    j0 = cp.tile(cp.arange(field_width), field_height * C)
    j1 = stride * cp.tile(cp.arange(out_width), out_height)
    i = i0.reshape(-1, 1) + i1.reshape(1, -1)
    j = j0.reshape(-1, 1) + j1.reshape(1, -1)

    k = cp.repeat(cp.arange(C), field_height * field_width).reshape(-1, 1)

    return (k.astype(int), i.astype(int), j.astype(int))


def im2col_indices(x, field_height, field_width, padding=1, stride=1):
    """An implementation of im2col based on some fancy indexing"""
    # Zero-pad the input
    x_padded = cp.pad(
        x, ((0, 0), (0, 0), (padding, padding), (padding, padding)), mode="constant"
    )

    k, i, j = get_im2col_indices(x.shape, field_height, field_width, padding, stride)

    cols = x_padded[:, k, i, j]
    C = x.shape[1]
    cols = cols.transpose(1, 2, 0).reshape(field_height * field_width * C, -1)
    return cols


def col2im_indices(cols, x_shape, field_height=3, field_width=3, padding=1, stride=1):
    """An implementation of col2im based on fancy indexing and np.add.at or  cupyx.scatter_add"""
    N, C, H, W = x_shape
    H_padded, W_padded = H + 2 * padding, W + 2 * padding
    x_padded = cp.zeros((N, C, H_padded, W_padded), dtype=cols.dtype)
    k, i, j = get_im2col_indices(x_shape, field_height, field_width, padding, stride)
    cols_reshaped = cols.reshape(C * field_height * field_width, -1, N)
    cols_reshaped = cols_reshaped.transpose(2, 0, 1)
    cupyx.scatter_add(x_padded, (slice(None), k, i, j), cols_reshaped)
    if padding == 0:
        return x_padded
    return x_padded[:, :, padding:-padding, padding:-padding]


####################################### nn modules:###########################


class Linear:
    def __init__(self, BatchSize: int, InputSize: int, OutputSize: int):
        """
        X or A (BatchSize x InputSize)
        W (InputSize x OutputSize)
        Y (BatchSize x OutputSize)
        """
        self.BatchSize = BatchSize
        self.InputSize = InputSize
        self.OutputSize = OutputSize
        self.X = cp.zeros((BatchSize, InputSize), dtype=data_type)  # null
        self.Y = cp.zeros((BatchSize, OutputSize), dtype=data_type)

        self.W = (
            rng.standard_normal(size=(InputSize, OutputSize)) / cp.sqrt(InputSize / 2)
        ).astype(data_type)
        self.B = cp.zeros((1, OutputSize), dtype=data_type)

        self.dX = cp.zeros((BatchSize, InputSize), dtype=data_type)
        self.dW = cp.zeros((InputSize, OutputSize), dtype=data_type)
        self.dB = cp.zeros((1, OutputSize), dtype=data_type)

    def Forward(self, preX):
        self.X = preX
        iDOTmm(self.X, self.W, self.Y)
        iADDmv(self.Y, self.B, self.Y)
        return self.Y

    def Backward(self, dOut):
        iDOTmm(self.X.T.copy(), dOut, self.dW)
        iDOTmm(dOut, self.W.T.copy(), self.dX)
        # iADDmv(dOut, self.dB, dOut)
        self.dB = cp.sum(dOut, axis=0, keepdims=True)  # @ todo!!!
        # iADDvm(self.dB, dOut, self.dB)
        return self.dX

    def Update(self, lr=0.001):
        iHADsm(data_type(-lr), self.dW, self.dW)
        iHADsm(data_type(-lr), self.dB, self.dB)
        iADDmm(self.W, self.dW, self.W)
        iADDmv(self.B, self.dB, self.B)


class Conv:
    def __init__(self, Xshape, Wshape, stride=1, padding=1):
        """
        Xshape = (n_x, d_x, h_x, w_x)
        Wshape = (number of filters, Channel of filter, h_filter, w_filter)
        """
        if len(Xshape) != 4:
            raise Exception("Invalid Xshape dimension!")
        if len(Wshape) != 4:
            raise Exception("Invalid Wshape dimension!")
        self.Wshape = Wshape
        self.Xshape = Xshape

        self.stride = stride
        self.padding = padding

        self.n_filters, self.d_filter, self.h_filter, self.w_filter = self.Wshape
        self.n_x, self.d_x, self.h_x, self.w_x = self.Xshape
        h_out = (self.h_x - self.h_filter + 2 * self.padding) / self.stride + 1
        w_out = (self.w_x - self.w_filter + 2 * self.padding) / self.stride + 1

        if not h_out.is_integer() or not w_out.is_integer():
            raise Exception("Invalid output dimension!")

        self.h_out, self.w_out = int(h_out), int(w_out)

        #######

        self.W = (
            rng.standard_normal(
                size=(self.n_filters, self.d_filter, self.h_filter, self.w_filter)
            )
            / cp.sqrt(self.n_filters / 2.0)
        ).astype(data_type)

        self.B = cp.zeros((self.n_filters, 1), dtype=data_type)
        self.Y = cp.zeros(
            (self.n_x, self.n_filters, self.h_out, self.w_out), dtype=data_type
        )

        self.Wcol = cp.array([0], dtype=data_type)  # null

        self.Xcol = cp.zeros(
            (
                self.n_filters,
                self.d_filter,
                self.h_filter,
                self.w_filter,
                self.n_x,
                self.h_out,
                self.w_out,
            ),
            dtype=data_type,
        )

        self.dXcol = cp.zeros(
            (
                self.d_filter,
                self.h_filter,
                self.w_filter,
                self.n_x,
                self.h_out,
                self.w_out,
            ),
            dtype=data_type,
        )

        self.dX = cp.zeros(self.Xshape, dtype=data_type)
        self.dW = cp.zeros(self.Wshape, dtype=data_type)
        self.dB = cp.zeros((self.n_filters, 1), dtype=data_type)

    def Forward(self, preX):
        self.Xcol = im2col_indices(
            preX, self.h_filter, self.w_filter, padding=self.padding, stride=self.stride
        )
        self.Wcol = self.W.reshape(self.n_filters, -1).copy()

        iDOTmm(self.Wcol, self.Xcol, self.Y)
        self.Y = self.Y.reshape(self.n_filters, -1)
        iADDvm(self.B, self.Y, self.Y)
        self.Y = self.Y.reshape(self.n_filters, self.h_out, self.w_out, self.n_x)
        self.Y = self.Y.transpose(3, 0, 1, 2).copy()
        return self.Y

    def Backward(self, dOut):
        self.dB = self.dB.reshape(self.n_filters)
        cp.sum(dOut, axis=(0, 2, 3), out=self.dB)  # @todo!!!
        self.dB = self.dB.reshape(self.n_filters, -1)

        dout_reshaped = dOut.transpose(1, 2, 3, 0).reshape(self.n_filters, -1).copy()
        iDOTmm(dout_reshaped, self.Xcol.T.copy(), self.dW)
        self.dW = self.dW.reshape(self.Wshape).copy()

        W_reshape = self.W.reshape(self.n_filters, -1)

        iDOTmm(W_reshape.T.copy(), dout_reshaped, self.dXcol)
        self.dX = col2im_indices(
            self.dXcol,
            self.Xshape,
            self.h_filter,
            self.w_filter,
            padding=self.padding,
            stride=self.stride,
        )
        return self.dX

    def Update(self, lr=0.001):
        self.dW = self.dW.reshape(self.n_filters, -1)
        iHADsm(data_type(-lr), self.dW, self.dW)
        iHADsm(data_type(-lr), self.dB, self.dB)
        iADDmm(self.W, self.dW.reshape(self.Wshape), self.W)
        iADDvm(self.B, self.dB, self.B)


class Sigmoid:
    def __init__(self, BatchSize: int, OutputSize: int):
        self.Out = cp.array([0], dtype=data_type)
        self.dX = cp.zeros((BatchSize, OutputSize), dtype=data_type)

    def Forward(self, X):
        self.Out = (-1 * X).copy()
        cp.exp(self.Out, out=self.Out, dtype=data_type)
        cp.divide(1.0, (1.0 + self.Out), out=self.Out, dtype=data_type)
        return self.Out

    def Backward(self, dOut):
        iHADmm(self.Out, (1.0 - self.Out), self.dX)
        iHADmm(self.dX, dOut, self.dX)
        return self.dX

    def Update(self, lr=0.001):
        return lr


class Reshape:
    def __init__(self, Inshape, Outshape):
        self.InSh = Inshape
        self.OutSh = Outshape

    def Forward(self, X):
        return X.reshape(self.OutSh).copy()

    def Backward(self, dX):
        return dX.reshape(self.InSh).copy()

    def Update(self, lr=0.001):
        return lr


class Relu:
    def __init__(self):
        self.In = cp.array([0], dtype=data_type)
        self.Out = cp.array([0], dtype=data_type)
        self.dX = cp.array([0], dtype=data_type)

    def Forward(self, X):
        self.In = X.copy()
        self.Out = X
        self.Out[self.In < 0] = 0
        return self.Out

    def Backward(self, dOut):
        self.dX = dOut
        self.dX[self.In <= 0] = 0
        return self.dX

    def Update(self, lr=0.001):
        return lr


class LRelu:
    def __init__(self, leak=0.01):
        self.In = cp.array([0], dtype=data_type)
        self.Out = cp.array([0], dtype=data_type)
        self.dX = cp.array([0], dtype=data_type)
        self.leak = data_type(leak)

    def Forward(self, X):
        self.In = X.copy()
        self.Out = X
        self.Out[self.In < 0] *= self.leak
        return self.Out

    def Backward(self, dOut):
        self.dX = dOut
        self.dX[self.In <= 0] *= self.leak
        return self.dX

    def Update(self, lr=0.001):
        return lr


###################################################################


def OneHot(labels, Category):
    y = cp.zeros((labels.size, Category), dtype=data_type)
    for i in range(labels.size):
        y[i, labels[i]] = 1.0
    return y


####################################################################


class MSEloss:
    def __init__(self, ClassSize):
        print(f"{ITALIC}{RED}{self.__class__.__name__}{RESET}")
        self.ClassSize = ClassSize
        self.__LossVal = 0

    def __call__(self) -> float:
        res = self.__LossVal
        self.__LossVal = 0
        return res

    def Backward(self, Y_pred, Y):
        ttt = Y_pred - OneHot(Y, self.ClassSize)
        tmp = Y_pred.copy()
        iHADmm(ttt, ttt, tmp)
        self.__LossVal = max(0.5 * cp.sum(tmp) / Y.size, self.__LossVal)
        return ttt / Y.size


class CrossEntropyloss:
    def __init__(self):
        print(f"[INFO]\t{ITALIC}{RED}{self.__class__.__name__}{RESET}")
        self.__LossVal = 0

    def __call__(self) -> float:
        res = self.__LossVal
        self.__LossVal = 0
        return res

    def Backward(self, Y_pred, Y):
        """
        X is the output from fully connected layer (num_examples x num_classes)
        y is labels (num_examples x 1)
            Note that y is not one-hot encoded vector.
            It can be computed as y.argmax(axis=1) from one-hot encoded vectors of labels if required.
        """
        m = Y_pred.shape[0]
        eX = cp.exp(Y_pred - cp.max(Y_pred, axis=1, keepdims=True))
        p = eX / eX.sum(axis=1, keepdims=True)
        log_likelihood = -cp.log(p[list(range(m)), Y])
        self.__LossVal = max(cp.sum(log_likelihood) / m, self.__LossVal)
        grad = p
        grad[list(range(m)), Y] -= 1
        grad = grad / m
        grad = cp.clip(grad, -1e10, 1e10)
        return grad.astype(data_type)


class SparseMaxloss:
    def __init__(self):
        print(f"[INFO]\t{ITALIC}{RED}{self.__class__.__name__}{RESET}")
        self.__LossVal = 0

    def __call__(self) -> float:
        res = self.__LossVal
        self.__LossVal = 0
        return res

    @staticmethod
    def sparsemax(z):
        """Sparsemax activation function (forward pass)."""
        z = z - cp.max(z, axis=-1, keepdims=True)  # numerical stability
        z_sorted = cp.sort(z, axis=-1)[..., ::-1]  # sort descending

        k = cp.arange(1, z.shape[1] + 1, dtype=z.dtype)
        z_cumsum = cp.cumsum(z_sorted, axis=1)
        bound = 1 + k * z_sorted
        is_gt = bound > z_cumsum

        k_max = cp.clip(is_gt.sum(axis=-1), a_min=1, a_max=None).astype(int)
        tau = (z_cumsum[cp.arange(z.shape[0]), k_max - 1] - 1) / k_max

        output = cp.clip(z - tau[:, cp.newaxis], a_min=0, a_max=None)
        return output

    def Backward(self, logits, labels):
        """Sparsemax loss backward pass (gradient w.r.t. logits)."""
        probs = SparseMaxloss.sparsemax(logits)
        one_hot = OneHot(labels, logits.shape[1])
        support = (probs >= 0).astype(data_type)

        v = probs - one_hot
        mean_v = cp.sum(v * support, axis=1, keepdims=True) / cp.sum(
            support, axis=1, keepdims=True
        )
        self.__LossVal = max(mean_v.max(), self.__LossVal)
        grad = support * (v - mean_v)
        return grad.astype(data_type)


########################################################################


class MaxPool:
    def __init__(self, Xshape, size=2, stride=2):
        self.Xshape = Xshape
        self.n, self.d, self.h, self.w = self.Xshape
        n, d, h, w = self.Xshape
        h_out = (h - size) / stride + 1
        w_out = (w - size) / stride + 1
        if not w_out.is_integer() or not h_out.is_integer():
            raise Exception("Invalid output dimension!")
        self.h_out, self.w_out = int(h_out), int(w_out)

        self.size = size
        self.stride = stride
        self.Yshape = (self.n, self.d, self.h_out, self.w_out)

    def Forward(self, X):
        X_reshaped = X.reshape(self.n * self.d, 1, self.h, self.w)
        self.X_col = im2col_indices(
            X_reshaped, self.size, self.size, padding=0, stride=self.stride
        )

        self.max_idx = cp.argmax(self.X_col, axis=0)

        out = self.X_col[self.max_idx, list(range(self.max_idx.size))]

        out = out.reshape(self.h_out, self.w_out, self.n, self.d)
        self.out = out.transpose(2, 3, 0, 1)

        return self.out

    def Backward(self, dout):
        dX_col = cp.zeros_like(self.X_col)

        dout_col = dout.transpose(2, 3, 0, 1).ravel()

        dX_col[self.max_idx, list(range(dout_col.size))] = dout_col

        dX = col2im_indices(
            dX_col,
            (self.n * self.d, 1, self.h, self.w),
            self.size,
            self.size,
            padding=0,
            stride=self.stride,
        )
        dX = dX.reshape(self.Xshape)

        return dX

    def Update(self, lr=0.001):
        return lr


class AvgPool:
    def __init__(self, Xshape, size=2, stride=2):
        self.Xshape = Xshape
        self.n, self.d, self.h, self.w = self.Xshape
        n, d, h, w = self.Xshape
        h_out = (h - size) / stride + 1
        w_out = (w - size) / stride + 1
        if not w_out.is_integer() or not h_out.is_integer():
            raise Exception("Invalid output dimension!")
        self.h_out, self.w_out = int(h_out), int(w_out)

        self.size = size
        self.stride = stride
        self.Yshape = (self.n, self.d, self.h_out, self.w_out)

    def Forward(self, X):
        X_reshaped = X.reshape(self.n * self.d, 1, self.h, self.w)
        self.X_col = im2col_indices(
            X_reshaped, self.size, self.size, padding=0, stride=self.stride
        )

        out = cp.mean(self.X_col, axis=0)

        out = out.reshape(self.h_out, self.w_out, self.n, self.d)
        self.out = out.transpose(2, 3, 0, 1)

        return self.out

    def Backward(self, dout):
        dX_col = cp.zeros_like(self.X_col)

        dout_col = dout.transpose(2, 3, 0, 1).ravel()

        dX_col[:, list(range(dout_col.size))] = 1.0 / dX_col.shape[0] * dout_col

        dX = col2im_indices(
            dX_col,
            (self.n * self.d, 1, self.h, self.w),
            self.size,
            self.size,
            padding=0,
            stride=self.stride,
        )
        dX = dX.reshape(self.Xshape)

        return dX

    def Update(self, lr=0.001):
        return lr
