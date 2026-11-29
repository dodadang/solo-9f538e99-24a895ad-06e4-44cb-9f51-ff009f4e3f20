"""Pydantic request/response schemas (validation lives only at the API edge)."""
from __future__ import annotations

from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator, model_validator

CardId = Literal["A", "B"]


class SessionRequest(BaseModel):
    """Initial expert residency.

    Two independent worker processes each resident exactly one expert; the
    third expert starts swapped out.  This call also resets all batch state.
    """

    card_a_expert: int = Field(..., ge=0, le=2, description="专家初始驻留在卡 A")
    card_b_expert: int = Field(..., ge=0, le=2, description="专家初始驻留在卡 B")

    @model_validator(mode="after")
    def _distinct(self) -> "SessionRequest":
        if self.card_a_expert == self.card_b_expert:
            raise ValueError("两张卡的初始驻留专家必须不同")
        return self


class TokenIn(BaseModel):
    token_id: str = Field(..., min_length=1)
    home_card: CardId
    vector: list[float] = Field(..., description="分量必须落在 [-1, 1]")
    experts: list[int] = Field(..., min_length=2, max_length=2, description="两个不同专家")
    coefficients: list[float] = Field(..., min_length=2, max_length=2)
    error_cap: float = Field(..., gt=0, description="逐分量误差上限（严格为正）")

    @field_validator("vector")
    @classmethod
    def _vector_bounds(cls, v: list[float]) -> list[float]:
        from .experts import DIM_IN

        if len(v) != DIM_IN:
            raise ValueError(f"向量维度必须为 {DIM_IN}")
        if any(x < -1.0 or x > 1.0 for x in v):
            raise ValueError("向量分量必须在 [-1, 1] 内")
        return v

    @field_validator("experts")
    @classmethod
    def _expert_values(cls, v: list[int]) -> list[int]:
        from .experts import EXPERT_IDS

        if any(e not in EXPERT_IDS for e in v):
            raise ValueError(f"专家编号必须属于 {list(EXPERT_IDS)}")
        if v[0] == v[1]:
            raise ValueError("两个专家必须不同")
        return v

    @model_validator(mode="after")
    def _lengths(self) -> "TokenIn":
        if len(self.coefficients) != 2:
            raise ValueError("合成系数必须与专家一一对应（2 个）")
        return self


class BatchRequest(BaseModel):
    swap_limit: int = Field(..., ge=0, description="全批换入次数上限")
    cross_limit: int = Field(..., ge=0, description="跨卡送算条数上限")
    cross_byte_limit: Optional[int] = Field(
        default=None,
        ge=0,
        description="跨卡输入字节总额度（按实际传输的二进制向量正文计，"
                    "int8 量化含缩放参数）；留空表示不限制",
    )
    tokens: list[TokenIn] = Field(..., min_length=1, max_length=6)

    @model_validator(mode="after")
    def _unique_ids(self) -> "BatchRequest":
        ids = [t.token_id for t in self.tokens]
        if len(set(ids)) != len(ids):
            raise ValueError("token_id 必须唯一")
        return self


class OpenBatchRequest(BatchRequest):
    """开批请求；可指定第几次换入注入一次失败（仅模拟一次）。"""

    fail_swap_index: Optional[int] = Field(
        default=None,
        ge=1,
        description="1 起算：让第 N 次换入调用失败；留空表示不注入失败",
    )


class QuantizedVector(BaseModel):
    """int8 量化载荷：整数码 + 一个 FP32 缩放参数，执行卡先还原再实算。"""

    codes: list[int] = Field(..., min_length=1, description="int8 整数码")
    scale: float = Field(..., ge=0.0, description="逐向量缩放参数 s，x̂ = s·q")

    @field_validator("codes")
    @classmethod
    def _code_bounds(cls, v: list[int]) -> list[int]:
        if any(q < -127 or q > 127 for q in v):
            raise ValueError("int8 整数码必须落在 [-127, 127] 内")
        return v


class ComputeItem(BaseModel):
    token_id: str = Field(..., min_length=1)
    vector: Optional[list[float]] = Field(
        default=None, description="原精度 FP32 输入（本地或原精度跨卡）")
    quantized: Optional[QuantizedVector] = Field(
        default=None, description="int8 量化输入（量化跨卡）；与 vector 二选一")

    @model_validator(mode="after")
    def _exactly_one(self) -> "ComputeItem":
        if (self.vector is None) == (self.quantized is None):
            raise ValueError("vector 与 quantized 必须且只能提供一个")
        return self


class ComputeIn(BaseModel):
    expert_id: int
    items: list[ComputeItem] = Field(..., min_length=1)

    @property
    def token_ids(self) -> list[str]:
        return [it.token_id for it in items]


class SwapIn(BaseModel):
    expert_id: int
    simulate_failure: bool = False
