"""Symmetric per-vector int8 quantization for cross-card inputs.

链路吃紧时，跨卡送算的输入向量可从 FP32 改成 int8 传输，执行卡收到后
还原成浮点再实算（专家本身仍是 FP32 线性映射）。

量化方案
========
对称、逐向量（每个向量一个缩放参数）：

    s       = max_i |x_i| / 127            （全零向量取 s = 0）
    q_i     = clamp(round(x_i / s), -127, 127)      ∈ [-127, 127] 的整数
    x̂_i     = s * q_i

还原误差 |x̂_i - x_i| ≤ s / 2（四舍五入误差），全零向量误差为 0。

字节口径（只按实际传输的二进制向量正文计）
==========================================
* 原精度 FP32：每分量 4 字节，无额外参数 -> ``4 * DIM_IN``；
* int8：每分量 1 字节 + 1 个 FP32 缩放参数 -> ``DIM_IN + 4``。

线性专家 ``y = W x`` 的量化贡献误差（合成系数为 c）逐分量最坏界：

    |c| * (s/2) * max_j Σ_i |W[j, i]|
"""
from __future__ import annotations

from .experts import max_abs_row_sum

INT8_MAX = 127
FP32_BYTES = 4
INT8_BYTES = 1
SCALE_BYTES = 4  # 缩放参数按一个 FP32 计字节


def fp32_vector_bytes(dim_in: int) -> int:
    """原精度跨卡输入的二进制字节数：FP32 向量正文，无附加参数。"""
    return FP32_BYTES * dim_in


def int8_vector_bytes(dim_in: int) -> int:
    """int8 跨卡输入的二进制字节数：int8 正文 + FP32 缩放参数。"""
    return INT8_BYTES * dim_in + SCALE_BYTES


def quantize_vector(x: list[float]) -> tuple[list[int], float]:
    """对称 int8 量化，返回 (整数码列表, 缩放参数)。"""
    peak = max(abs(float(v)) for v in x)
    if peak == 0.0:
        return [0] * len(x), 0.0
    scale = peak / INT8_MAX
    codes = [
        max(-INT8_MAX, min(INT8_MAX, round(float(v) / scale))) for v in x
    ]
    return codes, scale


def dequantize_vector(codes: list[int], scale: float) -> list[float]:
    """执行卡侧：把 int8 载荷还原成浮点向量后再实算。"""
    return [float(q) * float(scale) for q in codes]


def quant_error_bound(expert_id: int, coef: float, scale: float) -> float:
    """量化跨卡输入对该专家贡献的逐分量最坏误差上界。

    |c| * (s/2) * 专家矩阵最大绝对行和；scale=0（全零向量）时为 0。
    """
    return abs(float(coef)) * (float(scale) / 2.0) * max_abs_row_sum(expert_id)


def payload_bytes(payload: dict, dim_in: int) -> int:
    """按实际传输的二进制正文统计一条跨卡输入的字节数。"""
    if "quantized" in payload and payload["quantized"] is not None:
        return int8_vector_bytes(dim_in)
    return fp32_vector_bytes(dim_in)
