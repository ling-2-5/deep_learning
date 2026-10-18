"""From-scratch NumPy implementations of the required network modules.

Implemented (all with explicit forward/backward passes):

* :class:`GELU`            - tanh-approximation GELU activation
* :class:`Linear`         - fully connected layer, config ``in_features, out_features, bias``
* :class:`CrossEntropyLoss` - logits -> scalar loss (mean reduction)
* :class:`Adam`           - Adam optimiser, config ``lr``
* :class:`Conv2d`         - 2D convolution, config ``in_channels, out_channels, kernel_size, stride, bias``
* :class:`SwitchNorm2d`   - Switchable Normalization (arXiv:1907.10473), config ``num_features``

forward(in-out)
backward(gradient)

Plus a few helpers required to assemble a small CNN:
:class:`MaxPool2d`, :class:`Flatten` and :class:`Sequential`.
"""

# At the very end: at the Loss function, we generate `grad_out`, 
# the starting point of the entire backpropagation.


from __future__ import annotations  # annotation for class

import math #scalar
from typing import List, Optional, Sequence, Tuple #optional,parameter can be one type or none

import numpy as np

Array = np.ndarray


# ---------------------------------------------------------------------------
# basic tool: Parameter w,b container and small utilities
# ---------------------------------------------------------------------------
class Parameter:
    """A trainable tensor, w,b, mirroring the role of ``torch.nn.Parameter``."""
    # contain parameter m, b and clear gradient
    def __init__(self, data: Array, name: str = ""): # input data(type array), input name
        self.data = np.asarray(data, dtype=np.float32)  # convert data to numpy
        self.grad = np.zeros_like(self.data) # contain grad: same shape with data, but all 0,
        self.name = name

    def zero_grad(self) -> None: # def a function to clear grad, ->none, don't return anything
        self.grad[...] = 0.0

    def __repr__(self) -> str:  # when print, not participate with calculating
        return f"Parameter(name={self.name!r}, shape={self.data.shape})"


def _uniform_bound(fan_in: int) -> float: # _class: internal private class, input number of channels
    """Bound used by PyTorch's default ``kaiming_uniform_(a=sqrt(5))`` init."""
    # kaiming uniform to keep random in[-bound,bound]
    return 1.0 / math.sqrt(fan_in)


def _softmax(x: Array, axis: int = -1) -> Array:
    # forward: e^zi/sigma_j e^zj 
    # axis: int= -1,calculate last dimension 
    x = x - np.max(x, axis=axis, keepdims=True) # translation, prevent too large number, engineering
    e = np.exp(x)
    return e / np.sum(e, axis=axis, keepdims=True)


def _softmax_backward(soft_out: Array, grad_out: Array, axis: int = -1) -> Array:
    """Gradient of a softmax given its output and the upstream gradient."""
    #grad_out is input by forward gradient
    # soft_out: probability by softmax
    dot = np.sum(grad_out * soft_out, axis=axis, keepdims=True)
    return soft_out * (grad_out - dot)
    # dl/dz = p * (dl/dp - sigma_j (p*dl/dp))


# ---------------------------------------------------------------------------
# Activation: GELU (tanh approximation)
# ---------------------------------------------------------------------------
# backward input: dl/dy, output: dl/dy*dy/dx , 不断往前传 更新成上一级的
class GELU:
    """Gaussian Error Linear Unit using the tanh approximation.
    ``GELU(x) ~= 0.5 * x * (1 + tanh(sqrt(2/pi) * (x + 0.044715 * x**3)))``
    """

    # constant
    _C = math.sqrt(2.0 / math.pi)
    _A = 0.044715

    def __init__(self) -> None:
        self._cache: Optional[Array] = None

    @staticmethod # don't need self to get
    def _inner(x: Array) -> Array:
        return GELU._C * (x + GELU._A * (x * x * x))

    def forward(self, x: Array) -> Array:
        x = np.asarray(x)
        # =0.5 * x * (1 + tanh(_inner(x)))
        inner = self._inner(x)
        t = np.tanh(inner)
        self._cache = (x, inner, t) # preserve
        return 0.5 * x * (1.0 + t)

    def backward(self, grad_out: Array) -> Array:
        x, inner, t = self._cache
        # d/dx [0.5 x (1 + tanh(inner))]
        dtanh = 1.0 - t * t # tanh derivative
        dinner = self._C * (1.0 + 3.0 * self._A * x * x) #inner-x derivative
        return grad_out * (0.5 * (1.0 + t) + 0.5 * x * dtanh * dinner)
        # backward = grad_out*gradient

    def parameters(self) -> List[Parameter]:
        return []


# ---------------------------------------------------------------------------
# Linear layer
# ---------------------------------------------------------------------------
class Linear:
    """Fully connected layer ``y = x @ W.T + b``.

    Parameters
    array-tensor
    ----------
    in_features, out_features : int
    bias : bool, default True, whether use bias
    """ 
    # initial w,b， during _init_, we set parameter information
    def __init__(self, in_features: int, out_features: int, bias: bool = True,
                 seed: Optional[int] = None) -> None: #whether a fixed  seed
        self.in_features = in_features
        self.out_features = out_features
        rng = np.random.default_rng(seed)
        bound = _uniform_bound(in_features)
        w = rng.uniform(-bound, bound, size=(out_features, in_features)) #Sample weight matrix from uniform distribution.
        self.weight = Parameter(w.astype(np.float32), "weight") # Wrap weight array into trainable Parameter object.
        if bias: # if use bias
            b = rng.uniform(-bound, bound, size=(out_features,))
            self.bias: Optional[Parameter] = Parameter(b.astype(np.float32), "bias")
        else:
            self.bias = None
        self._x: Optional[Array] = None # Create private attribute to cache(/kæʃ/) input tensor x in forward pass.

    def forward(self, x: Array) -> Array:
        # y = x*w_T( + bias )
        self._x = x #cache x for backward
        y = x @ self.weight.data.T
        if self.bias is not None:
            y = y + self.bias.data
        return y

    def backward(self, grad_out: Array) -> Array:
        x = self._x
        self.weight.grad = grad_out.T @ x # dl/dw=grad_out*x
        if self.bias is not None:
            self.bias.grad = grad_out.sum(axis=0) #Sum gradients over batch dimension to get bias gradient.
        return grad_out @ self.weight.data

    def parameters(self) -> List[Parameter]:
        params = [self.weight]
        if self.bias is not None:
            params.append(self.bias)
        return params #Return a list containing all trainable parameters (weight and optional bias) for optimizer.


# ---------------------------------------------------------------------------
# Cross-entropy loss
# batch cross-entropy: loss = 1/n* sigma_i(-log(p_i,traget_i)),     p_i = softmax(logits)
# log(softmax(z))=log(ez/sum ez)= z - log(sum ez)
# ---------------------------------------------------------------------------
class CrossEntropyLoss:
    """Mean cross-entropy over a batch of logits.

    ``forward(logits, target)`` returns a Python float; ``backward()`` returns the
    gradient with respect to ``logits``.
    """

    def __init__(self) -> None:
        self._probs: Optional[Array] = None
        self._target: Optional[Array] = None 

    def forward(self, logits: Array, target: Array) -> float:
        logits = np.asarray(logits) # logits：last linear layer output
        target = np.asarray(target).astype(np.int64)  #real labels [1,..,100]
        # numerically stable log-softmax
        shifted = logits - logits.max(axis=1, keepdims=True) #stability
        log_sum_exp = np.log(np.sum(np.exp(shifted), axis=1, keepdims=True)) #Compute log-sum-exp for log-softmax.
        log_probs = shifted - log_sum_exp #  log(softmax(z))=log(ez/sum ez)= z - log(sum ez)
        n = logits.shape[0] # n is batch size
        self._probs = np.exp(log_probs) #self,_probs= softmax(z)
        self._target = target
        loss = -log_probs[np.arange(n), target].mean()
        self._n = n
        return float(loss)

    def backward(self) -> Array: # is the start of backward, form loss
        # dl/dz = 1/n * (p_ik - y_ik), z=logits, pik is prob of k-th class in i-th sample, yik = 1 when fit, otherwise=0 
        grad = self._probs.copy()
        grad[np.arange(self._n), self._target] -= 1.0 # when match its target, grad-1
        # i=j, yi=1, gra=1/n * (pj - 1); i！j, gra=1/n * (pj)
        return grad / self._n #average grad, send to linear(last layer) as its grad_out

    def parameters(self) -> List[Parameter]: # no trainable parameters
        return []


# ---------------------------------------------------------------------------
# Adam optimiser
# ---------------------------------------------------------------------------
# normal gd: θ_t = θ_{t-1} -  lr*g_t，    gt: current gradient
# first moment: m_t = β*m_t-1 + （1-β）* g
# second moment：v_t = β*v_t-1 + （1-β）* g*g
# updata: θ_t = θ_{t-1} -  lr*m_t/ε+根号下v_t
 

class Adam: # forward, loss, backward, optimizer
    """Adam optimiser
    initial parameter, grad history, update parameter
    """
# pytorch initial parameter
    def __init__(self, lr: float = 1e-3, betas: Tuple[float, float] = (0.9, 0.999),
                 eps: float = 1e-8, weight_decay: float = 0.0,
                 params: Optional[Sequence[Parameter]] = None) -> None:
        self.lr = lr # keep basic lr
        self.beta1, self.beta2 = betas # Store momentum coefficients beta1=0.9,beta2=0.999,  beta bigger, more smooth
        self.eps = eps # Store /epsilon, a very small number, for numerical stability.
        self.weight_decay = weight_decay # Store weight decay coefficient. regularization by weight dacy， topic 3-cv1-34
        # g = g + weight_decay*p.data
        self.t = 0 #t counts the number of update steps.
        self._m: dict = {} #_m stores first moment (moving average of gradient).key:idx of parameter object, value:m
        self._v: dict = {} #_v stores second moment (moving average of squared gradient).
        # Register the list of trainable parameters.
        if params is not None:
            self.params = list(params)
        else:
            self.params: List[Parameter] = []

    def add_param_group(self, params: Sequence[Parameter]) -> None: # Append new trainable parameters to optimizer’s parameter list.
        self.params.extend(list(params))

    def zero_grad(self) -> None: # zero-grad, loss backward, optimizer
        for p in self.params:
            p.zero_grad()

    def step(self) -> None: # update
        self.t += 1
        b1, b2 = self.beta1, self.beta2
        for idx, p in enumerate(self.params):
            g = p.grad
            if self.weight_decay: # check whether regularization is used.
                # g = g + λθ， λ penalize large weights, constrain overfitting
                g = g + self.weight_decay * p.data

            if idx not in self._m: # if firstly update
                self._m[idx] = np.zeros_like(p.data) # m=0
                self._v[idx] = np.zeros_like(p.data) # v=0
            m, v = self._m[idx], self._v[idx]
            # m_t = β*m_t-1 + （1-β）* g
            # v_t = β*v_t-1 + （1-β）* g*g
            m[...] = b1 * m + (1.0 - b1) * g
            v[...] = b2 * v + (1.0 - b2) * (g * g)
            # Bias correction for first moment. because m0=0, beginning step m is too small
            m_hat = m / (1.0 - b1 ** self.t)
            v_hat = v / (1.0 - b2 ** self.t)
            p.data -= self.lr * m_hat / (np.sqrt(v_hat) + self.eps)

    def parameters(self) -> List[Parameter]:
        return []

# ---------------------------------------------------------------------------
# Conv2d
# ---------------------------------------------------------------------------
class Conv2d:
    """2D convolution implemented with vectorised im2col / col2im.
torch.nn.conv2d
    Parameters
    ----------
    in_channels, out_channels : int
    kernel_size : int or (int, int)
    stride : int or (int, int), default 1
    padding : int or (int, int), default 0
    bias : bool, default True
    '''
input: N, C, H, W
output: N
'''"""
# conv turn into matrix to speed up

    def __init__(self, in_channels: int, out_channels: int, kernel_size,
                 stride=1, padding=0, bias: bool = True,
                 seed: Optional[int] = None) -> None:
        # initialize convolution parameters and weights, bias
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.kernel_size = self._pair(kernel_size)
        self.stride = self._pair(stride)
        self.padding = self._pair(padding)

        kh, kw = self.kernel_size
        fan_in = in_channels * kh * kw # fan_in is parameters for each output channel, used for weight initialization.
        rng = np.random.default_rng(seed)
        bound = _uniform_bound(fan_in)
        w = rng.uniform(-bound, bound,
                        size=(out_channels, in_channels, kh, kw))
        self.weight = Parameter(w.astype(np.float32), "weight")
        if bias:
            b = rng.uniform(-bound, bound, size=(out_channels,))
            self.bias: Optional[Parameter] = Parameter(b.astype(np.float32), "bias")
        else:
            self.bias = None

        self._cache = None

    @staticmethod # static method, don't need self to get
    def _pair(v):
        if isinstance(v, (tuple, list)):
            return int(v[0]), int(v[1])
        return int(v), int(v)

    # -- im2col / col2im -----------------------------------------------------
    # image to columns
    def _im2col(self, xp: Array) -> Array:
        # each matrix got by a kernel, then become a column, then all columns become a matrix
        n, c, hp, wp = xp.shape
        kh, kw = self.kernel_size
        sh, sw = self.stride
        h_out = (hp - kh) // sh + 1 # number of output rows
        w_out = (wp - kw) // sw + 1
        windows = np.lib.stride_tricks.sliding_window_view(xp, (kh, kw), axis=(2, 3))
        # slide the kernel window over the input image, creating a view of all possible windows of size (kh, kw) across the height and width dimensions.
        windows = windows[:, :, ::sh, ::sw, :, :]          # (N,C,Hout,Wout,kh,kw)
        # -> (N, C, kh, kw, Hout, Wout) -> (N, C*kh*kw, Hout*Wout), flatten to 2-dimension
        # save the windows by stride, then transpose and reshape to get the final column representation.
        cols = windows.transpose(0, 1, 4, 5, 2, 3).reshape(n, c * kh * kw, -1)
        return np.ascontiguousarray(cols), h_out, w_out

    def _col2im(self, cols: Array, hp: int, wp: int) -> Array:
        # columns to image
        n = cols.shape[0]
        kh, kw = self.kernel_size
        sh, sw = self.stride
        h_out = (hp - kh) // sh + 1
        w_out = (wp - kw) // sw + 1
        cols6 = cols.reshape(n, self.in_channels, kh, kw, h_out, w_out) # 2 dimension to 6 dimension
        dxp = np.zeros((n, self.in_channels, hp, wp), dtype=cols.dtype) # initial gradient of input image with zeros
        for i in range(kh):
            for j in range(kw): # overlapping windows, add the gradient contributions from each column back to the appropriate locations in the input image gradient.
                dxp[:, :, i:i + h_out * sh:sh, j:j + w_out * sw:sw] += cols6[:, :, i, j]
        return dxp

    def forward(self, x: Array) -> Array:
        n, c, h, w = x.shape
        assert c == self.in_channels, "channel mismatch"
        # add padding to input image, 
        ph, pw = self.padding
        if ph or pw:
            xp = np.pad(x, ((0, 0), (0, 0), (ph, ph), (pw, pw)))
        else:
            xp = x
        cols, h_out, w_out = self._im2col(xp) # convert input image to columns
        w2 = self.weight.data.reshape(self.out_channels, -1)      # (Cout, Cin*kh*kw)
        # batched matmul: (Cout, K) x (N, K, L) -> (N, Cout, L)
        out = np.matmul(w2, cols) # batched manual, matrix multiplication 
        if self.bias is not None:
            out = out + self.bias.data[None, :, None]
        out = out.reshape(n, self.out_channels, h_out, w_out)
        self._cache = (x, xp, cols, h_out, w_out)
        return out

    def backward(self, grad_out: Array) -> Array:
        x, xp, cols, h_out, w_out = self._cache
        n = x.shape[0]
        ph, pw = self.padding
        g = grad_out.reshape(n, self.out_channels, -1)           # (N, Cout, L)
        w2 = self.weight.data.reshape(self.out_channels, -1)
        # weight gradient: sum_n g[n] @ cols[n]^T
        self.weight.grad = np.matmul(g, cols.transpose(0, 2, 1)).sum(axis=0
                            ).reshape(self.weight.data.shape)
        if self.bias is not None:
            self.bias.grad = grad_out.sum(axis=(0, 2, 3))
        # input gradient: (K, Cout) x (N, Cout, L) -> (N, K, L)
        dcols = np.matmul(w2.T, g) # feature map gradient, input gradient in column form
        # overlapping windows, add the gradient contributions 
        dxp = self._col2im(dcols, xp.shape[2], xp.shape[3])
        if ph or pw:
            dx = dxp[:, :, ph:ph + x.shape[2], pw:pw + x.shape[3]]
        else:
            dx = dxp
        return dx

    # return learnable parameters for updata
    def parameters(self) -> List[Parameter]:
        params = [self.weight]
        if self.bias is not None:
            params.append(self.bias)
        return params


# ---------------------------------------------------------------------------
# SwitchNorm2d
# ---------------------------------------------------------------------------
class SwitchNorm2d:
    """Switchable Normalization for 2D feature maps (arXiv:1907.10473).

    The normalisation statistics of Instance-, Layer- and Batch-Normalization are
    estimated independently and fused with learnable, softmax-normalised weights.
    A per-channel affine transform (``weight``/``bias``) is applied afterwards.

    Parameters
    ----------
    num_features : int   number of input channels ``C``
    eps : float          numerical stability constant
    """

    def __init__(self, num_features: int, eps: float = 1e-5,
                 seed: Optional[int] = None) -> None:
        self.num_features = num_features
        self.eps = eps
        self.weight = Parameter(np.ones(num_features, dtype=np.float32), "weight")
        self.bias = Parameter(np.zeros(num_features, dtype=np.float32), "bias")
        # Three values each for the instance / layer / batch statistics.
        self.mean_weight = Parameter(np.ones(3, dtype=np.float32), "mean_weight")
        self.var_weight = Parameter(np.ones(3, dtype=np.float32), "var_weight")
        self._cache = None

    def forward(self, x: Array) -> Array:
        x = np.asarray(x)
        n, c, h, w = x.shape
        assert c == self.num_features, "channel mismatch"
        m = h * w

        x_col = x.reshape(n, c, m) # flatten spatial dimensions (h,w) for computing statistics
        # mu and var for instance, layer and batch normalization
        mu_in = x_col.mean(axis=2, keepdims=True).reshape(n, c, 1, 1)
        var_in = x_col.var(axis=2, keepdims=True).reshape(n, c, 1, 1)
        mu_ln = x.mean(axis=(1, 2, 3), keepdims=True)          # (N,1,1,1), (c,h,w)
        var_ln = x.var(axis=(1, 2, 3), keepdims=True)
        mu_bn = x.mean(axis=(0, 2, 3), keepdims=True)          # (1,C,1,1), (n,h,w)
        var_bn = x.var(axis=(0, 2, 3), keepdims=True)

        wm = _softmax(self.mean_weight.data) # softmax to get the weights for mean and variance, so that they sum to 1
        wv = _softmax(self.var_weight.data)

        mu = wm[0] * mu_in + wm[1] * mu_ln + wm[2] * mu_bn
        var = wv[0] * var_in + wv[1] * var_ln + wv[2] * var_bn
        inv = 1.0 / np.sqrt(var + self.eps)
        xhat = (x - mu) * inv

        gamma = self.weight.data.reshape(1, c, 1, 1)
        beta = self.bias.data.reshape(1, c, 1, 1)
        y = gamma * xhat + beta

        self._cache = dict(x=x, mu=mu, var=var, inv=inv, xhat=xhat,
                           mu_in=mu_in, var_in=var_in, mu_ln=mu_ln, var_ln=var_ln,
                           mu_bn=mu_bn, var_bn=var_bn, wm=wm, wv=wv,
                           n=n, c=c, m=m)
        return y

    def backward(self, grad_out: Array) -> Array:
        s = self._cache
        x, mu, var, inv, xhat = s["x"], s["mu"], s["var"], s["inv"], s["xhat"]
        n, c, m = s["n"], s["c"], s["m"]
        wm, wv = s["wm"], s["wv"]

        gamma = self.weight.data.reshape(1, c, 1, 1)
        self.weight.grad = (grad_out * xhat).sum(axis=(0, 2, 3))
        self.bias.grad = grad_out.sum(axis=(0, 2, 3))

        # outer gradient
        d_xhat = grad_out * gamma
        # inner gradient
        dx = d_xhat * inv
        d_mu = -(d_xhat * inv).sum(axis=(2, 3), keepdims=True)          # (N,C,1,1)
        d_inv = (d_xhat * (x - mu)).sum(axis=(2, 3), keepdims=True)     # (N,C,1,1)
        d_var = d_inv * (-0.5) * (var + self.eps) ** (-1.5)             # (N,C,1,1)

        # gradients wrt the softmax mixing weights, gradienr of weight mean and variance
        d_wm = np.array([
            np.sum(d_mu * s["mu_in"]),
            np.sum(d_mu * s["mu_ln"]),
            np.sum(d_mu * s["mu_bn"]),
        ])
        d_wv = np.array([
            np.sum(d_var * s["var_in"]),
            np.sum(d_var * s["var_ln"]),
            np.sum(d_var * s["var_bn"]),
        ])
        self.mean_weight.grad = _softmax_backward(wm, d_wm)
        self.var_weight.grad = _softmax_backward(wv, d_wv)

        # distribute to each statistic then back to x
        d_mu_in = d_mu * wm[0]
        d_mu_ln = (d_mu * wm[1]).sum(axis=1, keepdims=True)             # (N,1,1,1)
        d_mu_bn = (d_mu * wm[2]).sum(axis=0, keepdims=True)             # (1,C,1,1)
        d_var_in = d_var * wv[0]
        d_var_ln = (d_var * wv[1]).sum(axis=1, keepdims=True)
        d_var_bn = (d_var * wv[2]).sum(axis=0, keepdims=True)

        # instance normalization backprop (group size m)
        dx = dx + d_mu_in / m + d_var_in * 2.0 * (x - s["mu_in"]) / m
        # layer normalization backprop (group size c*m)
        k_ln = c * m
        dx = dx + d_mu_ln / k_ln + d_var_ln * 2.0 * (x - s["mu_ln"]) / k_ln
        # batch normalization backprop (group size n*m)
        k_bn = n * m
        dx = dx + d_mu_bn / k_bn + d_var_bn * 2.0 * (x - s["mu_bn"]) / k_bn
        return dx

    def parameters(self) -> List[Parameter]:
        return [self.weight, self.bias, self.mean_weight, self.var_weight]


# ---------------------------------------------------------------------------
# Pooling and shape helpers
# ---------------------------------------------------------------------------
class MaxPool2d:
    """Non-overlapping (or strided) 2D max pooling with argmax-based backward."""

    def __init__(self, kernel_size, stride=None, padding=0) -> None:
        self.kernel_size = Conv2d._pair(kernel_size)
        self.stride = Conv2d._pair(stride if stride is not None else kernel_size)
        self.padding = Conv2d._pair(padding)
        self._cache = None

    def forward(self, x: Array) -> Array:
        n, c, h, w = x.shape
        kh, kw = self.kernel_size
        sh, sw = self.stride
        ph, pw = self.padding
        xp = np.pad(x, ((0, 0), (0, 0), (ph, ph), (pw, pw)),
                    constant_values=-np.inf) if (ph or pw) else x
        hp, wp = xp.shape[2], xp.shape[3]
        h_out = (hp - kh) // sh + 1
        w_out = (wp - kw) // sw + 1
        windows = np.lib.stride_tricks.sliding_window_view(xp, (kh, kw), axis=(2, 3))
        windows = windows[:, :, ::sh, ::sw, :, :]                       # (N,C,Hout,Wout,kh,kw)
        flat = windows.reshape(n, c, h_out, w_out, kh * kw)
        idx = np.argmax(flat, axis=-1)
        out = np.take_along_axis(flat, idx[..., None], axis=-1)[..., 0]
        self._cache = (x, xp, idx, h_out, w_out)
        return out

    def backward(self, grad_out: Array) -> Array:
        x, xp, idx, h_out, w_out = self._cache
        n, c, hp, wp = xp.shape
        kh, kw = self.kernel_size
        sh, sw = self.stride
        ph, pw = self.padding
        dxp = np.zeros_like(xp)
        dy = grad_out.reshape(n, c, h_out, w_out, 1)
        kh_idx = idx // kw
        kw_idx = idx % kw
        row = np.arange(h_out)[None, None, :, None] * sh + kh_idx
        col = np.arange(w_out)[None, None, None, :] * sw + kw_idx
        np.add.at(dxp, (np.arange(n)[:, None, None, None],
                        np.arange(c)[None, :, None, None], row, col), dy[..., 0])
        if ph or pw:
            dx = dxp[:, :, ph:ph + x.shape[2], pw:pw + x.shape[3]]
        else:
            dx = dxp
        return dx

    def parameters(self) -> List[Parameter]:
        return []


class Flatten:
    """Flattens all dimensions except the batch dimension."""

    def __init__(self) -> None:
        self._shape = None

    def forward(self, x: Array) -> Array:
        self._shape = x.shape
        return x.reshape(x.shape[0], -1)

    def backward(self, grad_out: Array) -> Array:
        return grad_out.reshape(self._shape)

    def parameters(self) -> List[Parameter]:
        return []


class Sequential:
    """Chains modules together, running forward and backward in order."""

    def __init__(self, *modules) -> None:
        self.modules = list(modules)

    def forward(self, x: Array) -> Array:
        for module in self.modules:
            x = module.forward(x)
        return x

    def backward(self, grad_out: Array) -> Array:
        for module in reversed(self.modules):
            grad_out = module.backward(grad_out)
        return grad_out

    def parameters(self) -> List[Parameter]:
        params: List[Parameter] = []
        for module in self.modules:
            params.extend(module.parameters())
        return params

    def __iter__(self):
        return iter(self.modules)

    def __getitem__(self, idx):
        return self.modules[idx]
