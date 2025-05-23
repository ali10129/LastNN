# %%

import cupy as cp
import libs.NN as NN

NN.method_type = "normal32"
# NN.method_type = "normal16"
# NN.method_type = "semiMul32"
# NN.method_type = "semiMul16"
# NN.method_type = "semiMul8"

if NN.method_type in ("normal32", "semiMul32"):
    NN.data_type = cp.float32
elif NN.method_type in ("normal16", "semiMul16", "semiMul8"):
    NN.data_type = cp.float16
else:
    raise RuntimeError("> Only 16 or 32 bit floating point is supported by cupy")

NN.init()

# %%
loss_fn = NN.SparseMaxloss()

# Dummy test data
logits = cp.array(
    [[1.0, 1.0, 1.05], [1.3, 1.2, 1.5]], dtype=NN.data_type
)  # shape (2, 3)
labels = cp.array([2, 1], dtype=cp.int32)  # class indices for each sample

# Forward pass
loss = loss_fn.calcloss(logits, labels)
print("Loss per sample:", loss)
print("Mean loss:", cp.mean(loss).item())

# Backward pass
grad = loss_fn.Backward(logits, labels)
print("Gradient shape:", grad.shape)
print("Gradient:\n", grad)

# %%
import torch


def sparsemax(logits):
    """
    Sparsemax activation function.
    logits: Tensor of shape (batch_size, num_classes)
    Returns:
        probs: Tensor of same shape, sparse probability distributions
    """
    z = logits - logits.max(dim=1, keepdim=True).values  # numerical stability
    z_sorted, _ = torch.sort(z, dim=1, descending=True)

    k = torch.arange(1, z.shape[1] + 1, device=logits.device).float()
    z_cumsum = torch.cumsum(z_sorted, dim=1)
    bound = 1 + k * z_sorted
    is_gt = (bound > z_cumsum).float()

    k_max = is_gt.sum(dim=1)
    k_max_safe = k_max.clamp(min=1).long()  # avoid indexing error

    tau = (z_cumsum[torch.arange(z.shape[0]), k_max_safe - 1] - 1) / k_max

    probs = torch.clamp(z - tau.unsqueeze(1), min=0)
    return probs


class SparsemaxLoss(torch.nn.Module):
    def forward(self, logits, target):
        """
        logits: (batch_size, num_classes)
        target: (batch_size,) with class indices
        """
        probs = sparsemax(logits)
        one_hot = torch.nn.functional.one_hot(
            target, num_classes=logits.size(1)
        ).float()
        loss = 0.5 * ((probs - one_hot) ** 2).sum(dim=1)
        return loss.mean(), probs

    def backward(self, logits, target):
        probs = sparsemax(logits)
        one_hot = torch.nn.functional.one_hot(
            target, num_classes=logits.size(1)
        ).float()
        support = (probs >= 0).float()
        v = probs - one_hot
        mean_v = (v * support).sum(dim=1, keepdim=True) / support.sum(
            dim=1, keepdim=True
        )
        grad = support * (v - mean_v)
        return grad


logits = torch.tensor([[1.0, 1.0, 1.05], [1.3, 1.2, 1.5]], dtype=torch.float32)
labels = torch.tensor([2, 1])

loss_fn = SparsemaxLoss()

loss, probs = loss_fn(logits, labels)
grad = loss_fn.backward(logits, labels)

print("Sparsemax Output:\n", probs)
print("Loss:", loss.item())
print("Gradient:\n", grad)

# %%
