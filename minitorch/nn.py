from typing import Tuple

import numpy as np

from .autodiff import Context
from .fast_ops import FastOps
from .tensor import Tensor
from .tensor_data import index_to_position, to_index
from .tensor_functions import Function, rand, tensor


def tile(input: Tensor, kernel: Tuple[int, int]) -> Tuple[Tensor, int, int]:
    """Reshape an image tensor for 2D pooling

    Args:
    ----
        input: batch x channel x height x width
        kernel: height x width of pooling

    Returns:
    -------
        Tensor of size batch x channel x new_height x new_width x (kernel_height * kernel_width)
        as well as the new_height and new_width value.
    """
    batch, channel, height, width = input.shape
    kh, kw = kernel
    assert height % kh == 0
    assert width % kw == 0

    new_height = height // kh
    new_width = width // kw

    out = input.contiguous().view(batch, channel, new_height, kh, new_width, kw)
    out = out.permute(0, 1, 2, 4, 3, 5).contiguous()
    out = out.view(batch, channel, new_height, new_width, kh * kw)
    return out, new_height, new_width


def avgpool2d(input: Tensor, kernel: Tuple[int, int]) -> Tensor:
    tiled, new_height, new_width = tile(input, kernel)
    out = tiled.sum(4) / float(kernel[0] * kernel[1])
    return out.view(input.shape[0], input.shape[1], new_height, new_width)


def argmax(input: Tensor, dim: int) -> Tensor:
    m = max(input, dim)
    return input == m


class Max(Function):
    @staticmethod
    def forward(ctx: Context, input: Tensor, dim: Tensor) -> Tensor:
        axis = int(dim.item())

        out_shape = list(input.shape)
        out_shape[axis] = 1
        out = input.zeros(tuple(out_shape))
        out._tensor._storage[:] = float("-inf")

        in_storage, in_shape, in_strides = input.tuple()
        out_storage, out_shape_arr, out_strides = out.tuple()

        out_index = np.zeros(len(out_shape_arr), dtype=np.int32)
        in_index = np.zeros(len(in_shape), dtype=np.int32)

        for i in range(len(out_storage)):
            to_index(i, out_shape_arr, out_index)

            for j in range(len(in_shape)):
                in_index[j] = out_index[j]

            best = float("-inf")
            for k in range(in_shape[axis]):
                in_index[axis] = k
                pos = index_to_position(in_index, in_strides)
                val = in_storage[pos]
                if val > best:
                    best = val

            out_pos = index_to_position(out_index, out_strides)
            out_storage[out_pos] = best

        ctx.save_for_backward(input, out, axis)
        return out

    @staticmethod
    def backward(ctx: Context, grad_output: Tensor):
        input, out, axis = ctx.saved_values
        return (input == out) * grad_output, 0.0


def max(input: Tensor, dim: int) -> Tensor:
    return Max.apply(input, tensor([dim], backend=input.backend))


def softmax(input: Tensor, dim: int) -> Tensor:
    e = input.exp()
    return e / e.sum(dim)


def logsoftmax(input: Tensor, dim: int) -> Tensor:
    m = max(input, dim)
    shifted = input - m
    return shifted - shifted.exp().sum(dim).log()


def maxpool2d(input: Tensor, kernel: Tuple[int, int]) -> Tensor:
    tiled, new_height, new_width = tile(input, kernel)
    out = max(tiled, 4)
    return out.view(input.shape[0], input.shape[1], new_height, new_width)


def dropout(input: Tensor, rate: float, ignore: bool = False) -> Tensor:
    if ignore:
        return input
    mask = rand(input.shape, backend=input.backend) > rate
    return input * mask
