"""Resource-constrained batch planner (pure logic, no I/O, easy to unit test).

资源模型
========
* 两张卡（A/B），每卡常驻一个专家；``swap`` 把目标专家换入某张卡（顶掉当前
  驻留专家），每次换入计 1 次换入额度。
* 某 token 的某个待处置专家有三种选择：
    - LOCAL  : 专家当前驻留在该 token 的归属卡上，直接算，无成本；
    - CROSS  : 专家驻留在另一张卡，跨卡送算，1 条跨卡额度
               （每个 token×专家组合计一条），跨卡输入可选两种编码：
                 * fp32：原精度向量，按 FP32 二进制正文计字节，无额外误差；
                 * int8：量化向量，按 int8 正文 + FP32 缩放参数计字节，
                   执行卡还原后实算，引入逐分量量化误差界；
    - SWAP   : 在归属卡上把该专家换入，1 次换入额度，随后 LOCAL 计算；
    - SKIP   : 省算该专家（每个 token 至多省 1 个），仅当
               |coef| * 专家矩阵最大绝对行和 <= 逐分量误差上限 时合法。
* DROP 仅在部分模式（无法全交齐 / 换入失败重排）使用：整个 token 标未完成。

误差账
======
每个 token 的逐分量误差界由两类误差逐分量相加构成，合计不得超过该 token 的
``error_cap``：
  * 省算误差：|c_e| * 专家矩阵最大绝对行和；
  * 量化误差：|c_e| * (s/2) * 专家矩阵最大绝对行和（s 为该向量量化缩放）。
本地实算与原精度跨卡实算不产生误差。

目标按字典序：
  1) 交付尽可能多的 token；
  2) 其中完整计算（无省算；量化实算仍算实算）的 token 尽可能多；
  3) 换入次数尽可能省；
  4) 跨卡送算条数尽可能省；
  5) 量化跨卡条数尽可能省（字节够用时优先原精度，保数值精度）；
  6) 跨卡字节尽可能省。

重排场景（换入失败后）可通过 ``precomputed`` / ``pre_skipped`` 告知规划器
哪些专家在失败前已经实算/省算：它们不产生任何成本，也不再出现在待处置列表；
``pre_error`` 传入失败前已占用的逐分量误差（省算/量化），新误差只能在
``error_cap - pre_error`` 的余额内发生。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional

from .experts import DIM_IN, skip_error_bound
from .quantization import (
    fp32_vector_bytes,
    int8_vector_bytes,
    quant_error_bound,
)

CARD_A = "A"
CARD_B = "B"
OTHER = {CARD_A: CARD_B, CARD_B: CARD_A}


@dataclass(frozen=True)
class Action:
    kind: str            # swap / compute / skip / drop
    token_id: str
    expert_id: int
    card: Optional[str] = None      # compute: 实际算的卡；swap: 换入的卡
    cross: bool = False             # compute 是否跨卡送算
    quantized: bool = False         # 跨卡输入是否 int8 量化
    cost_swap: int = 0
    cost_cross: int = 0
    cost_bytes: int = 0             # 跨卡输入实际传输字节（含缩放参数）
    error_bound: float = 0.0        # 该动作引入的逐分量误差界
    reason: str = ""


@dataclass
class PlanResult:
    feasible: bool
    full_delivery: bool
    actions: list[Action] = field(default_factory=list)
    delivered: list[str] = field(default_factory=list)
    dropped: list[str] = field(default_factory=list)
    skipped: list[tuple[str, int]] = field(default_factory=list)
    quantized: list[tuple[str, int]] = field(default_factory=list)
    swaps_used: int = 0
    cross_used: int = 0
    bytes_used: int = 0
    fully_computed: int = 0
    note: str = ""

    @property
    def quantized_cross_used(self) -> int:
        return len(self.quantized)


# --------------------------------------------------------------------------- #
# 输入归一化（可含失败前已算/已省的专家）
# --------------------------------------------------------------------------- #
def _normalise_tokens(
    tokens: list[dict],
    precomputed: Optional[dict[str, set[int]]] = None,
    pre_skipped: Optional[dict[str, set[int]]] = None,
    pre_error: Optional[dict[str, float]] = None,
) -> list[dict]:
    precomputed = precomputed or {}
    pre_skipped = pre_skipped or {}
    pre_error = pre_error or {}
    out = []
    for t in tokens:
        pairs = sorted(zip(t["experts"], t["coefficients"]),
                       key=lambda p: p[0])
        done = precomputed.get(t["token_id"], set()) | pre_skipped.get(
            t["token_id"], set())
        remaining = [(e, float(c)) for e, c in pairs if e not in done]
        # 无 vector 的调用方（纯规划测试）按全零向量处理：量化缩放为 0
        vector = list(t.get("vector") or [0.0] * DIM_IN)
        out.append(
            {
                "token_id": t["token_id"],
                "home_card": t["home_card"],
                "vector": vector,
                "experts": [e for e, _ in remaining],
                "coefficients": [c for _, c in remaining],
                "error_cap": float(t["error_cap"]),
                "already_skipped": len(pre_skipped.get(t["token_id"], set())),
                "error_used": float(pre_error.get(t["token_id"], 0.0)),
            }
        )
    return out


def _skip_ok(token: dict, expert: int, coef: float, error_used: float) -> bool:
    bound = skip_error_bound(expert, coef)
    return error_used + bound <= token["error_cap"] + 1e-12


def _quant_ok(token: dict, expert: int, coef: float, scale: float,
              error_used: float) -> bool:
    bound = quant_error_bound(expert, coef, scale)
    return error_used + bound <= token["error_cap"] + 1e-12


# --------------------------------------------------------------------------- #
# 深度优先搜索（记忆化）
# --------------------------------------------------------------------------- #
def _search(
    tokens: list[dict],
    initial_residency: dict[str, int],
    swap_limit: int,
    cross_limit: int,
    byte_limit: Optional[int],
    allow_drop: bool,
    dim_in: int,
    vector_scale: dict[str, float],
) -> PlanResult:
    n = len(tokens)
    # byte_limit=None 表示不设字节上限；用一个必然够用的大值统一走预算逻辑
    unlimited = byte_limit is None
    bytes_budget = byte_limit if not unlimited else sum(
        fp32_vector_bytes(dim_in) * max(1, len(t["experts"])) for t in tokens
    )
    memo: dict = {}

    def expert_choices(token: dict, expert: int, coef: float,
                       view: dict[str, int], error_used: float
                       ) -> list[list[Action]]:
        """给定当前驻留视图，生成单个专家的所有合法处置（含处置后视图）。"""
        home = token["home_card"]
        tid = token["token_id"]
        choices: list[list[Action]] = []
        if view[home] == expert:
            choices.append([Action("compute", tid, expert, home,
                                   reason="本地实算")])
        else:
            other = OTHER[home]
            if view[other] == expert:
                # 跨卡送算：原精度与 int8 量化两种编码，均各计 1 条跨卡
                choices.append([Action(
                    "compute", tid, expert, other,
                    cross=True, cost_cross=1,
                    cost_bytes=fp32_vector_bytes(dim_in),
                    reason="跨卡送算（原精度 FP32）")])
                scale = vector_scale[tid]
                qbound = quant_error_bound(expert, coef, scale)
                if _quant_ok(token, expert, coef, scale, error_used):
                    choices.append([Action(
                        "compute", tid, expert, other,
                        cross=True, quantized=True, cost_cross=1,
                        cost_bytes=int8_vector_bytes(dim_in),
                        error_bound=qbound,
                        reason="跨卡送算（int8 量化，执行卡还原实算）")])
            choices.append([
                Action("swap", tid, expert, home, cost_swap=1,
                       reason=f"卡{home}换入专家{expert}"),
                Action("compute", tid, expert, home,
                       reason="换入后本地实算"),
            ])
        if token["already_skipped"] == 0 and _skip_ok(
            token, expert, coef, error_used
        ):
            bound = skip_error_bound(expert, coef)
            choices.append([Action(
                "skip", tid, expert, home, error_bound=bound,
                reason="省算（误差界达标）")])
        return choices

    def dfs_token(i, residency, swap_left, cross_left, bytes_left):
        """token 级递归：处理第 i 个 token 的所有专家，再进入下一个 token。

        得分元组语义（字典序从高到低）：
            (交付数, -省算数, -换入次数, -跨卡条数, -量化条数, -跨卡字节, 后缀动作)
        """
        if swap_left < 0 or cross_left < 0 or bytes_left < 0:
            return None
        if i == n:
            return (0, 0, 0, 0, 0, 0, [])

        key = (i, residency[CARD_A], residency[CARD_B],
               swap_left, cross_left, bytes_left)
        if key in memo:
            return memo[key]

        token = tokens[i]
        # 专家处理顺序：当前归属卡已驻留的专家优先（零成本先算），
        # 其余按编号稳定排序。顺序只影响搜索效率与动作聚拢程度，
        # 所有组合仍由专家级递归完整枚举。
        expert_pairs = list(zip(token["experts"], token["coefficients"]))
        expert_pairs.sort(key=lambda ec: (
            0 if residency[token["home_card"]] == ec[0] else 1, ec[0]
        ))

        # 部分模式：整体放弃该 token，驻留与额度不变
        drop_option = None
        if allow_drop:
            sub = dfs_token(i + 1, dict(residency), swap_left, cross_left,
                            bytes_left)
            if sub is not None:
                drop_option = (
                    sub[0], sub[1], sub[2], sub[3], sub[4], sub[5],
                    [Action("drop", token["token_id"], -1,
                            reason="余额不足，标记未完成")] + sub[6],
                )

        def dfs_expert(j, view, sw_left, cr_left, by_left, skipped_here,
                       quant_here, err_used, prefix,
                       used_swap, used_cross, used_bytes):
            """专家级递归：处置当前 token 的第 j 个待处置专家。

            used_* 记录本 token 已用资源，最终并入后缀得分，保证得分元组的
            资源分量覆盖“当前 token + 后续所有 token”；err_used 累计本 token
            已发生的省算/量化误差，硬性约束 err_used <= error_cap。
            """
            if j == len(expert_pairs):
                sub = dfs_token(i + 1, dict(view), sw_left, cr_left, by_left)
                if sub is None:
                    return None
                # (交付, -省算, -换入, -跨卡, -量化, -字节)：先省换入，
                # 再省跨卡，再尽量保原精度，最后省字节
                return (
                    1 + sub[0],
                    -skipped_here + sub[1],
                    -(used_swap + (-sub[2])),
                    -(used_cross + (-sub[3])),
                    -(quant_here + (-sub[4])),
                    -(used_bytes + (-sub[5])),
                    prefix + sub[6],
                )

            e, coef = expert_pairs[j]
            best_local = None
            for opt in expert_choices(token, e, coef, view, err_used):
                if skip_used_this_token + skipped_here + (
                    1 if any(a.kind == "skip" for a in opt) else 0
                ) > 1:
                    continue
                ds = sum(a.cost_swap for a in opt)
                dc = sum(a.cost_cross for a in opt)
                db = sum(a.cost_bytes for a in opt)
                derr = sum(a.error_bound for a in opt)
                if err_used + derr > token["error_cap"] + 1e-12:
                    continue
                new_view = dict(view)
                for a in opt:
                    if a.kind == "swap":
                        new_view[a.card] = a.expert_id
                is_skip = any(a.kind == "skip" for a in opt)
                is_quant = any(a.quantized for a in opt)
                cand = dfs_expert(
                    j + 1, new_view, sw_left - ds, cr_left - dc, by_left - db,
                    skipped_here + (1 if is_skip else 0),
                    quant_here + (1 if is_quant else 0),
                    err_used + derr,
                    prefix + opt,
                    used_swap + ds, used_cross + dc, used_bytes + db,
                )
                if cand is not None and (
                    best_local is None or cand[:6] > best_local[:6]
                ):
                    best_local = cand
            return best_local

        skip_used_this_token = 0
        keep_option = dfs_expert(
            0, dict(residency), swap_left, cross_left, bytes_left, 0, 0,
            token["error_used"], [], 0, 0, 0,
        ) if token["experts"] else dfs_token(
            i + 1, dict(residency), swap_left, cross_left, bytes_left
        )

        candidates = [c for c in (drop_option, keep_option) if c is not None]
        result = max(candidates, key=lambda c: c[:6]) if candidates else None
        memo[key] = result
        return result

    root = dfs_token(0, dict(initial_residency), swap_limit, cross_limit,
                     bytes_budget)
    if root is None:
        return PlanResult(feasible=False, full_delivery=False,
                          note="三限（换入/跨卡/字节）内不存在可交付方案")
    actions = root[6]
    return _build_result(actions, tokens, allow_drop, byte_limit is None)


def _build_result(actions: list[Action], tokens: list[dict],
                  allow_drop: bool, byte_unlimited: bool) -> PlanResult:
    delivered, dropped, skipped, quantized = [], [], [], []
    swaps = sum(a.cost_swap for a in actions)
    cross = sum(a.cost_cross for a in actions)
    used_bytes = sum(a.cost_bytes for a in actions)
    by_token: dict[str, list[Action]] = {}
    for a in actions:
        by_token.setdefault(a.token_id, []).append(a)
    for t in tokens:
        acts = by_token.get(t["token_id"], [])
        if any(a.kind == "drop" for a in acts):
            dropped.append(t["token_id"])
            continue
        delivered.append(t["token_id"])
        for a in acts:
            if a.kind == "skip":
                skipped.append((t["token_id"], a.expert_id))
            if a.quantized:
                quantized.append((t["token_id"], a.expert_id))
    # 失败前已省算的专家同样计入“非完整计算”；量化实算仍属实算
    fully = len(delivered) - len(skipped) - sum(
        1 for t in tokens if t["already_skipped"] and t["token_id"] in delivered
    )
    full_delivery = len(dropped) == 0
    budget_note = "（未设字节上限）" if byte_unlimited else ""
    note = (
        f"全部 token 可在三限内交齐{budget_note}" if full_delivery
        else f"三限内无法全交齐，交付 {len(delivered)}/{len(tokens)} 个"
             f" token，未完成: {', '.join(dropped) if dropped else '无'}"
    )
    return PlanResult(
        feasible=True,
        full_delivery=full_delivery,
        actions=actions,
        delivered=delivered,
        dropped=dropped,
        skipped=skipped,
        quantized=quantized,
        swaps_used=swaps,
        cross_used=cross,
        bytes_used=used_bytes,
        fully_computed=fully,
        note=note,
    )


def plan_full(tokens: list[dict], residency: dict[str, int],
              swap_limit: int, cross_limit: int,
              byte_limit: Optional[int] = None,
              precomputed: Optional[dict[str, set[int]]] = None,
              pre_skipped: Optional[dict[str, set[int]]] = None,
              pre_error: Optional[dict[str, float]] = None,
              dim_in: Optional[int] = None,
              vector_scale: Optional[dict[str, float]] = None) -> PlanResult:
    """尝试在三限内交齐全部 token；不可行则 feasible=False。"""
    from .experts import DIM_IN
    from .quantization import quantize_vector

    dim_in = dim_in or DIM_IN
    norm = _normalise_tokens(tokens, precomputed, pre_skipped, pre_error)
    if vector_scale is None:
        vector_scale = {
            t["token_id"]: quantize_vector(t["vector"])[1] for t in norm
        }
    result = _search(norm, residency, swap_limit, cross_limit, byte_limit,
                     allow_drop=False, dim_in=dim_in,
                     vector_scale=vector_scale)
    return result


def plan_partial(tokens: list[dict], residency: dict[str, int],
                 swap_limit: int, cross_limit: int,
                 byte_limit: Optional[int] = None,
                 precomputed: Optional[dict[str, set[int]]] = None,
                 pre_skipped: Optional[dict[str, set[int]]] = None,
                 pre_error: Optional[dict[str, float]] = None,
                 dim_in: Optional[int] = None,
                 vector_scale: Optional[dict[str, float]] = None) -> PlanResult:
    """按余额重排：允许放弃 token，最大化交付数与完整计算数。"""
    from .experts import DIM_IN
    from .quantization import quantize_vector

    dim_in = dim_in or DIM_IN
    norm = _normalise_tokens(tokens, precomputed, pre_skipped, pre_error)
    if vector_scale is None:
        vector_scale = {
            t["token_id"]: quantize_vector(t["vector"])[1] for t in norm
        }
    return _search(norm, residency, swap_limit, cross_limit, byte_limit,
                   allow_drop=True, dim_in=dim_in,
                   vector_scale=vector_scale)
