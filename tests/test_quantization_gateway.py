"""端到端集成测试：跨卡字节额度与 int8 量化链路。

覆盖：
* 字节额度收紧时网关自动改用 int8 量化跨卡，执行卡还原后实算；
* /batch 可查实际跨卡输入字节数（含缩放参数）与逐流明细；
* 字节够用时优先原精度 FP32；
* 量化误差计入 token 逐分量误差界且不超过 error_cap；
* 三限（换入/跨卡/字节）无法全交齐时 409 不开批；
* 换入失败后已用字节与量化误差保留，按余额重排；
* worker 侧量化载荷的还原实算与校验。
"""
from __future__ import annotations

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app import gateway
from app.experts import DIM_IN, EXPERT_MATRICES
from app.quantization import (
    dequantize_vector,
    fp32_vector_bytes,
    int8_vector_bytes,
    quant_error_bound,
    quantize_vector,
)

FP32_BYTES = fp32_vector_bytes(DIM_IN)
INT8_BYTES = int8_vector_bytes(DIM_IN)


@pytest.fixture()
def client(monkeypatch):
    from tests.test_gateway_integration import FakeWorkers

    fake = FakeWorkers()
    monkeypatch.setattr(gateway, "worker_swap", fake.swap)
    monkeypatch.setattr(gateway, "worker_compute", fake.compute)

    async def _reset(card: str) -> None:
        fake.reset()

    monkeypatch.setattr(gateway, "worker_reset", _reset)
    c = TestClient(gateway.app)
    c.post("/session", json={"card_a_expert": 0, "card_b_expert": 1})
    c.fake = fake  # type: ignore[attr-defined]
    return c


def _token(tid, home="A", experts=(0, 1), coefs=(0.5, 0.5), cap=1.0,
           vector=(0.1, -0.2, 0.3, -0.4)):
    return {
        "token_id": tid,
        "home_card": home,
        "vector": list(vector),
        "experts": list(experts),
        "coefficients": list(coefs),
        "error_cap": cap,
    }


def _quant_expected(token: dict, quant_experts: set[int]) -> list[float]:
    """按网关实际量化方式还原向量后的 NumPy 复算结果。"""
    codes, scale = quantize_vector(token["vector"])
    x = np.asarray(
        dequantize_vector(codes, scale) if quant_experts else token["vector"],
        dtype=float)
    out = np.zeros(3)
    for e, c in zip(token["experts"], token["coefficients"]):
        xe = x if e in quant_experts else np.asarray(token["vector"], float)
        out += c * (EXPERT_MATRICES[e] @ xe)
    return out.tolist()


def test_fp32_cross_when_byte_budget_generous(client):
    t = _token("t1", cap=1.0)
    body = {"swap_limit": 0, "cross_limit": 1,
            "cross_byte_limit": FP32_BYTES, "tokens": [t]}
    resp = client.post("/batch/open", json=body)
    assert resp.status_code == 200
    st = resp.json()
    assert st["usage"]["cross_bytes_used"] == FP32_BYTES
    assert st["usage"]["cross_transfers"][0]["encoding"] == "fp32"
    rec = client.get("/tokens/t1").json()
    assert rec["quantized_experts"] == []
    assert rec["error_bound"] == 0.0
    np.testing.assert_allclose(
        rec["output"], _quant_expected(t, set()), atol=1e-12)


def test_int8_cross_when_byte_budget_tight(client):
    t = _token("t1", cap=1.0)
    body = {"swap_limit": 0, "cross_limit": 1,
            "cross_byte_limit": FP32_BYTES - 1, "tokens": [t]}
    resp = client.post("/batch/open", json=body)
    assert resp.status_code == 200
    st = resp.json()
    # 实际跨卡字节：int8 正文 + 缩放参数
    assert st["usage"]["cross_bytes_used"] == INT8_BYTES
    assert st["usage"]["cross_bytes_remaining"] == (FP32_BYTES - 1) - INT8_BYTES
    transfer = st["usage"]["cross_transfers"][0]
    assert transfer["encoding"] == "int8" and transfer["bytes"] == INT8_BYTES
    assert transfer["from_card"] == "A" and transfer["to_card"] == "B"

    rec = client.get("/tokens/t1").json()
    assert rec["quantized_experts"] == [1]
    # 量化实算仍是完整计算（无省算）
    assert rec["fully_computed"] and rec["skipped_experts"] == []
    scale = quantize_vector(t["vector"])[1]
    expect_bound = quant_error_bound(1, 0.5, scale)
    assert rec["quant_error_bounds"]["1"] == pytest.approx(expect_bound)
    assert rec["error_bound"] == pytest.approx(expect_bound)
    assert rec["error_bound"] <= t["error_cap"] + 1e-12
    # 数值与“量化还原后实算”的独立复算一致
    np.testing.assert_allclose(
        rec["output"], _quant_expected(t, {1}), atol=1e-12)
    # 真实误差逐分量不超过声明界
    diff = np.abs(np.asarray(rec["output"]) - np.asarray(
        _quant_expected(t, set())))
    assert (diff <= expect_bound + 1e-12).all()


def test_byte_budget_infeasible_returns_409_without_touching_workers(client):
    t = _token("t1", cap=1.0)
    body = {"swap_limit": 0, "cross_limit": 1,
            "cross_byte_limit": INT8_BYTES - 1, "tokens": [t]}
    resp = client.post("/batch/open", json=body)
    assert resp.status_code == 409
    detail = resp.json()["detail"]
    assert detail["best_partial"]["dropped"] == ["t1"]
    assert client.fake.compute_calls == {"A": 0, "B": 0}
    # /batch/plan 同样体现三限不可行，且无副作用
    plan = client.post("/batch/plan", json=body).json()
    assert plan["feasible"] is False


def test_two_tokens_share_byte_budget(client):
    t1 = _token("t1", cap=1.0)
    t2 = _token("t2", cap=1.0, vector=(-0.5, 0.5, -0.5, 0.5))
    # 额度只够两条 int8（16 字节），不够一条 FP32 + 任何第二条
    body = {"swap_limit": 0, "cross_limit": 2,
            "cross_byte_limit": 2 * INT8_BYTES, "tokens": [t1, t2]}
    st = client.post("/batch/open", json=body).json()
    assert st["status"] == "delivered"
    assert st["usage"]["cross_bytes_used"] == 2 * INT8_BYTES
    assert st["usage"]["cross_used"] == 2
    encodings = sorted(x["encoding"] for x in st["usage"]["cross_transfers"])
    assert encodings == ["int8", "int8"]
    for t in (t1, t2):
        rec = client.get(f"/tokens/{t['token_id']}").json()
        assert rec["quantized_experts"] == [1]
        np.testing.assert_allclose(
            rec["output"], _quant_expected(t, {1}), atol=1e-12)


def test_quantized_error_preserved_through_swap_failure_replan(client):
    # 初始驻留 A=0,B=1。构造一个先冲出跨卡量化、再换入失败的场景：
    # t1(A): 专家1 跨卡（量化，占用字节与误差）+ 专家2 必须换入 A。
    # 给 1 次换入且注入失败：失败照计后换入余额为 0，专家2 无法处置；
    # 已传输的 int8 字节与量化误差必须保留，t1 标 unfinished。
    scale = quantize_vector([0.1, -0.2, 0.3, -0.4])[1]
    cap = quant_error_bound(1, 0.5, scale) + 0.5  # 容得下量化误差
    t1 = _token("t1", experts=(1, 2), cap=cap)
    body = {
        "swap_limit": 1,
        "cross_limit": 1,
        "cross_byte_limit": INT8_BYTES,
        "fail_swap_index": 1,
        "tokens": [t1],
    }
    st = client.post("/batch/open", json=body).json()
    assert st["status"] == "infeasible"
    assert st["failure"] is not None
    # 失败照计换入；跨卡字节保留不回滚
    assert st["usage"]["swaps_used"] == 1
    assert st["usage"]["cross_bytes_used"] == INT8_BYTES
    assert st["failure"]["cross_bytes_used_at_failure"] == INT8_BYTES
    rec = client.get("/tokens/t1").json()
    assert rec["status"] == "unfinished"
    # 专家1 的量化贡献与误差仍记录在案
    assert rec["quantized_experts"] == [1]
    assert rec["quant_error_bounds"]["1"] == pytest.approx(
        quant_error_bound(1, 0.5, scale))


def test_replan_reuses_quantized_contribution_without_rebilling(client):
    # t1: 专家1 跨卡量化 + 专家2 换入；第一次换入失败后，重排用第 2 次
    # 换入额度救回专家2。专家1 已冲出：重排不重复跨卡、不重复计字节。
    scale = quantize_vector([0.1, -0.2, 0.3, -0.4])[1]
    cap = quant_error_bound(1, 0.5, scale) + 0.5
    t1 = _token("t1", experts=(1, 2), cap=cap)
    body = {
        "swap_limit": 2,
        "cross_limit": 1,
        "cross_byte_limit": INT8_BYTES,
        "fail_swap_index": 1,
        "tokens": [t1],
    }
    st = client.post("/batch/open", json=body).json()
    assert st["status"] == "delivered"
    assert st["usage"]["swaps_used"] == 2          # 失败 1 + 重排 1
    assert st["usage"]["cross_used"] == 1          # 专家1 只跨一次
    assert st["usage"]["cross_bytes_used"] == INT8_BYTES
    rec = client.get("/tokens/t1").json()
    assert set(rec["computed_experts"]) == {1, 2}
    assert rec["quantized_experts"] == [1]
    np.testing.assert_allclose(
        rec["output"], _quant_expected(t1, {1}), atol=1e-12)


def test_negative_byte_limit_rejected(client):
    t = _token("t1")
    body = {"swap_limit": 0, "cross_limit": 1, "cross_byte_limit": -1,
            "tokens": [t]}
    assert client.post("/batch/plan", json=body).status_code == 422


def test_zero_byte_limit_blocks_any_cross(client):
    t = _token("t1", cap=1.0)
    # 专家 1 只能跨卡（或换入）；零字节 + 零换入 -> 无解 409
    body = {"swap_limit": 0, "cross_limit": 1, "cross_byte_limit": 0,
            "tokens": [t]}
    plan = client.post("/batch/plan", json=body).json()
    assert plan["feasible"] is False
    resp = client.post("/batch/open", json=body)
    assert resp.status_code == 409
    # 但允许换入时本地实算不耗字节，仍可交付
    body["swap_limit"] = 1
    ok = client.post("/batch/open", json=body).json()
    assert ok["status"] == "delivered"
    assert ok["usage"]["cross_bytes_used"] == 0


def test_worker_dequantizes_quantized_payload(monkeypatch):
    """直接对真实 worker 应用打 HTTP：量化载荷先还原再实算。"""
    from fastapi.testclient import TestClient

    import app.worker as worker_mod

    local = TestClient(worker_mod.app)
    codes, scale = quantize_vector([0.1, -0.2, 0.3, -0.4])
    # worker 默认驻留专家 0（INITIAL_EXPERT=0）
    resp = local.post("/compute", json={
        "expert_id": 0,
        "items": [{
            "token_id": "x",
            "quantized": {"codes": codes, "scale": scale},
        }],
    })
    assert resp.status_code == 200
    got = resp.json()["outputs"][0]
    assert got["encoding"] == "int8"
    x_hat = dequantize_vector(codes, scale)
    expect = (EXPERT_MATRICES[0] @ np.asarray(x_hat, float)).tolist()
    np.testing.assert_allclose(got["output"], expect, atol=1e-12)

    # 非驻留专家仍拒绝
    bad = local.post("/compute", json={
        "expert_id": 2,
        "items": [{"token_id": "y", "vector": [0.0] * DIM_IN}],
    })
    assert bad.status_code == 409
    # 码值越界被模型校验拦下
    bad_payload = local.post("/compute", json={
        "expert_id": 0,
        "items": [{"token_id": "z",
                   "quantized": {"codes": [128, 0, 0, 0], "scale": 0.1}}],
    })
    assert bad_payload.status_code == 422
