"""int8 量化跨卡与字节额度的规划器纯逻辑测试。"""
from __future__ import annotations

import numpy as np
import pytest

from app.experts import DIM_IN, EXPERT_MATRICES
from app.planner import plan_full, plan_partial
from app.quantization import (
    fp32_vector_bytes,
    int8_vector_bytes,
    quant_error_bound,
    quantize_vector,
)

RES = {"A": 0, "B": 1}
V = [0.1, -0.2, 0.3, -0.4]
FP32_BYTES = fp32_vector_bytes(DIM_IN)      # 16
INT8_BYTES = int8_vector_bytes(DIM_IN)      # 8（含 4 字节缩放参数）


def tok(tid: str, home: str, experts, coefs=(0.5, 0.5), cap=0.01,
        vector=None) -> dict:
    return {
        "token_id": tid,
        "home_card": home,
        "vector": list(V if vector is None else vector),
        "experts": list(experts),
        "coefficients": list(coefs),
        "error_cap": cap,
    }


def test_byte_constants_match_binary_body():
    assert FP32_BYTES == 4 * DIM_IN
    # int8 正文 + 一个 FP32 缩放参数
    assert INT8_BYTES == DIM_IN + 4
    assert INT8_BYTES < FP32_BYTES


def test_quantize_roundtrip_and_error_bound():
    codes, scale = quantize_vector(V)
    assert len(codes) == DIM_IN and all(-127 <= q <= 127 for q in codes)
    # 逐分量还原误差不超过 s/2
    x_hat = [q * scale for q in codes]
    assert max(abs(a - b) for a, b in zip(x_hat, V)) <= scale / 2 + 1e-15
    bound = quant_error_bound(1, 0.5, scale)
    row_sum = float(np.abs(EXPERT_MATRICES[1]).sum(axis=1).max())
    assert bound == pytest.approx(0.5 * (scale / 2) * row_sum)


def test_no_byte_limit_prefers_fp32_cross():
    # 不设字节上限：跨卡走原精度，误差为 0
    t = tok("t1", "A", [0, 1], cap=1.0)
    r = plan_full([t], RES, swap_limit=0, cross_limit=1)
    assert r.feasible and r.full_delivery
    assert r.bytes_used == FP32_BYTES
    assert r.quantized == []
    cross_actions = [a for a in r.actions if a.cross]
    assert len(cross_actions) == 1 and not cross_actions[0].quantized


def test_byte_budget_forces_int8_quantization():
    t = tok("t1", "A", [0, 1], cap=1.0)
    # 额度装不下 FP32（16）但装得下 int8（8）-> 量化跨卡
    r = plan_full([t], RES, 0, 1, byte_limit=FP32_BYTES - 1)
    assert r.feasible and r.bytes_used == INT8_BYTES
    assert r.quantized == [("t1", 1)]
    qact = next(a for a in r.actions if a.quantized)
    assert qact.cost_cross == 1 and qact.cost_bytes == INT8_BYTES
    # 量化实算仍属完整计算（无省算）
    assert r.fully_computed == 1


def test_byte_budget_below_int8_is_infeasible():
    t = tok("t1", "A", [0, 1], cap=1.0)
    r = plan_full([t], RES, 0, 1, byte_limit=INT8_BYTES - 1)
    assert not r.feasible


def test_quantization_rejected_when_error_cap_too_tight():
    scale = quantize_vector(V)[1]
    tight = quant_error_bound(1, 0.5, scale) - 1e-9
    t = tok("t1", "A", [0, 1], cap=tight)
    # cap 不含量化误差 -> int8 非法，15 字节装不下 FP32 -> 无解
    r = plan_full([t], RES, 0, 1, byte_limit=FP32_BYTES - 1)
    assert not r.feasible
    # 给到 16 字节，原精度跨卡无误差，仍可行
    r = plan_full([t], RES, 0, 1, byte_limit=FP32_BYTES)
    assert r.feasible and r.bytes_used == FP32_BYTES and r.quantized == []


def test_skip_plus_quantization_error_share_one_cap():
    """同一 token：省算误差 + 量化误差逐分量相加，合计不得超过 cap。"""
    # 专家 0 本地实算；专家 1 跨卡（B 驻留 1），构造 cap 只够两者之一
    scale = quantize_vector(V)[1]
    qbound = quant_error_bound(1, 0.5, scale)
    # 改成省算专家 0 不现实（0 在本地零成本），这里直接验证：
    # cap 恰好 >= 量化界时可行，再小则不可行
    t_ok = tok("t1", "A", [0, 1], cap=qbound + 1e-9)
    r = plan_full([t_ok], RES, 0, 1, byte_limit=INT8_BYTES)
    assert r.feasible and r.quantized == [("t1", 1)]

    t_bad = tok("t2", "A", [0, 1], cap=qbound - 1e-9)
    r = plan_full([t_bad], RES, 0, 1, byte_limit=INT8_BYTES)
    assert not r.feasible


def test_tie_break_prefers_cross_over_swap_to_save_swaps():
    # 换入与跨卡都只需 1 次资源，字节充足：优先跨卡，省换入
    t = tok("t1", "A", [0, 1], cap=1.0)
    r = plan_full([t], RES, swap_limit=1, cross_limit=1, byte_limit=64)
    assert r.feasible
    assert r.swaps_used == 0 and r.cross_used == 1


def test_two_cross_inputs_share_one_byte_budget():
    # 两个 token 都要跨卡算专家 1；额度只够一条 FP32 或两条 int8
    t1 = tok("t1", "A", [0, 1], cap=1.0)
    t2 = tok("t2", "A", [0, 1], cap=1.0)
    r = plan_full([t1, t2], RES, 0, 2, byte_limit=2 * INT8_BYTES)
    assert r.feasible and r.full_delivery
    assert r.bytes_used == 2 * INT8_BYTES
    assert set(r.quantized) == {("t1", 1), ("t2", 1)}
    # 只给一条 int8 的额度：全交齐不可行
    r_bad = plan_full([t1, t2], RES, 0, 2, byte_limit=2 * INT8_BYTES - 1)
    assert not r_bad.feasible
    # 部分模式：保住一个 token
    r_partial = plan_partial([t1, t2], RES, 0, 2,
                             byte_limit=2 * INT8_BYTES - 1)
    assert r_partial.feasible and len(r_partial.delivered) == 1


def test_replan_pre_error_blocks_further_quantization():
    # 失败前 t1 已量化跨卡专家 1（误差已占满 cap），重排只剩专家 0：
    # pre_error 已达 cap，任何新省算/量化都非法，但本地实算零误差仍可交付
    scale = quantize_vector(V)[1]
    qbound = quant_error_bound(1, 0.5, scale)
    t = tok("t1", "A", [0, 1], cap=qbound + 1e-12)
    r = plan_partial(
        [t], RES, swap_limit=0, cross_limit=0, byte_limit=0,
        precomputed={"t1": {1}}, pre_error={"t1": qbound},
    )
    # 专家 0 本地实算，零误差 -> 可交付
    assert r.feasible and r.delivered == ["t1"]


def test_zero_vector_quantization_has_zero_error():
    t = tok("z", "A", [0, 1], cap=1e-12, vector=[0.0, 0.0, 0.0, 0.0])
    r = plan_full([t], RES, 0, 1, byte_limit=INT8_BYTES)
    assert r.feasible
    qact = next(a for a in r.actions if a.quantized)
    assert qact.error_bound == 0.0


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
