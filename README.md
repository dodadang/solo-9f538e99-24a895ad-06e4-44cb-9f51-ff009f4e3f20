# 边缘 MoE 推理：换入/跨卡/字节三限调度

在边缘场景下，两张卡（两个独立进程）各常驻一个专家，共三个内置**无偏置线性
专家**。系统在「全批换入次数」「跨卡送算条数」和「跨卡输入字节总额度」三限
内，尽量给出完整结果：优先交齐尽可能多的 token，其次让完整计算（不省算）的
token 尽可能多。链路吃紧时，每条跨卡输入可改用 int8 量化，执行卡还原后实算。

## 架构

三个独立进程，进程间只通过 HTTP 通信，无共享内存：

| 进程 | 模块 | 职责 |
|------|------|------|
| `worker-a` | `app/worker.py` | 卡 A，常驻一个专家，提供换入/成批实算 |
| `worker-b` | `app/worker.py` | 卡 B，同上 |
| `gateway` | `app/gateway.py` | 编排：校验、规划、驱动 worker、加权求和、查询 |

- 专家矩阵在 `app/experts.py` 中用固定种子生成，三进程天然一致；专家是纯
  线性映射 `y = W_e x`（无偏置）。
- int8 量化/还原、字节口径与量化误差界集中在 `app/quantization.py`（纯
  Python 标准库实现，无额外依赖）。
- 网关 `app/gateway.py` 持有全部批次状态；规划器 `app/planner.py` 是纯函数，
  无 I/O，可独立单测。
- 技术栈：FastAPI + NumPy + Pydantic + Uvicorn。

## 核心规则

### 资源与动作

- **换入（swap）**：把某专家换入某张卡（顶掉当前驻留专家），计 1 次换入额度。
- **跨卡送算（cross）**：token 的归属卡未驻留目标专家、但另一张卡驻留时，
  把该 token 送到另一张卡算；每个「token × 专家」组合计 1 条跨卡额度，并按
  实际传输的二进制向量正文计跨卡字节。两种编码可选：
  - **原精度 FP32**：4 字节/分量，4 维向量共 16 字节，无附加参数、无误差；
  - **int8 量化**：1 字节/分量的整数码 + 1 个 FP32 缩放参数，4 维向量共
    8 字节；执行卡先 `x̂ = s·q` 还原成浮点，再走与原精度完全相同的 FP32
    线性映射。量化只发生在跨卡链路上，本地实算始终用原精度。
- **本地实算（local）**：专家正驻留在归属卡，零成本、零字节。
- **省算（skip）**：每个 token 至多省 1 个专家，且仅当误差界达标。

### int8 量化与字节口径

对称、逐向量量化（每个向量一个缩放参数）：

```
s   = max_i |x_i| / 127          （全零向量 s = 0）
q_i = clamp(round(x_i / s), -127, 127)
x̂_i = s · q_i                    （执行卡侧还原）
```

- 还原误差逐分量满足 `|x̂_i − x_i| ≤ s/2`；
- 字节只按**实际传输的二进制向量正文**计：FP32 为 `4·DIM_IN`，int8 为
  `DIM_IN + 4`（缩放参数按一个 FP32 计入）；本地实算不产生跨卡字节。

### 误差界（省算 + 量化合计不超 cap）

省掉专家 `e`（合成系数 `c_e`）时，输入分量满足 `|x_i| ≤ 1`，逐分量最坏误差：

```
省算误差上界 = |c_e| · max_j Σ_i |W_e[j, i]|
            = |c_e| · 专家矩阵最大绝对行和
```

量化跨卡专家 `e` 时，量化误差经线性映射传播后的逐分量最坏误差：

```
量化误差上界 = |c_e| · (s/2) · 专家矩阵最大绝对行和
```

两类误差**逐分量相加**作为该 token 的总误差界，合计不得超过其 `error_cap`；
本地实算与原精度跨卡实算不产生误差。量化实算仍属于实算，token 只要没有省算
专家就算「完整计算」。

### 规划目标（字典序）

1. 交付尽可能多的 token；
2. 其中完整计算（无省算）的 token 尽可能多；
3. 换入次数尽可能省；
4. 跨卡送算条数尽可能省；
5. 量化跨卡条数尽可能省（字节够用时优先原精度，保数值精度）；
6. 跨卡字节尽可能省。

第 3、4 项意味着：算齐的 token 一样多时，只要跨卡条数与字节额度允许，优先用
跨卡送算代替换入以省换入。规划器用带记忆化的深度优先搜索（token 级 + 专家级
两层递归），状态只依赖当前位置、驻留快照和三类剩余额度，可安全跨前缀复用。
6 个 token 规模下毫秒级返回。

### 开批与无解

- 网关先求「全交齐」方案；**换入次数、跨卡条数、跨卡字节三限内能交齐才开批**，
  否则返回 `409` 不动 worker，并在响应里附上能交付最多 token 的部分最优解。
- `cross_byte_limit` 留空表示不设字节上限（仍统计实际字节）。
- 部分模式允许整体放弃 token（标记 `unfinished`），已交付输出照常可查。

### 换入失败模拟

- 开批请求可带 `fail_swap_index`（1 起算），让第 N 次换入调用失败。
- 失败**照计一次换入额度**；两张卡驻留保持不变，已冲出的实算结果保留。
- **已用跨卡字节、已算贡献和对应误差（省算/量化）全部保留**：网关按剩余的
  换入/跨卡/字节余额，只重排未交付项；失败前已实算/已省算的专家通过
  `precomputed` / `pre_skipped` 复用，已占用的误差通过 `pre_error` 继续占用
  各 token 的 `error_cap`，不重复送算、不重复计费。
- 重排仍无法交付的 token 标 `unfinished`，其余正常交付、立即可查。

### 按专家成批实算

执行器把规划动作以 swap 为驻留硬边界分段，同一驻留期内同 `(卡, 专家)` 的
compute 合成一批调用 worker；任何 compute 发出时该卡必然正驻留目标专家。

## 快速开始（Docker Compose）

```bash
docker compose up --build
# 网关文档（含初始驻留设置）
open http://localhost:8000/docs
```

`docker-compose.yml` 启动三个服务：`worker-a`（初始驻留专家 0）、
`worker-b`（初始驻留专家 1）、`gateway`（映射到宿主 8000 端口）。

## 主要接口

| 方法/路径 | 说明 |
|-----------|------|
| `POST /session` | 指定两卡初始驻留专家并重置全部状态 |
| `POST /batch/plan` | 只规划不开批，返回最优方案与三限用量（无副作用） |
| `POST /batch/open` | 开批执行；可带 `fail_swap_index` 模拟换入失败 |
| `GET /batch` | 批次状态、三限用量（含**实际跨卡输入字节数**与逐流明细）、驻留、日志 |
| `GET /tokens/{id}` | 单 token 输出、误差界（省算+量化）、实算/省算/量化专家 |
| `GET /health` | 健康检查 |

worker 侧另有 `POST /swap`、`POST /compute`（支持 FP32/int8 混合成批）、
`POST /reset`、`GET /card`。

### 请求体示例

```json
{
  "swap_limit": 2,
  "cross_limit": 2,
  "cross_byte_limit": 24,
  "fail_swap_index": 1,
  "tokens": [
    {
      "token_id": "t1",
      "home_card": "A",
      "vector": [0.1, -0.2, 0.3, -0.4],
      "experts": [0, 2],
      "coefficients": [0.5, 0.5],
      "error_cap": 0.01
    }
  ]
}
```

`cross_byte_limit` 为可选字段（`>= 0`），留空表示不限制跨卡字节。校验规则：
至多 6 个 token；向量维度为 4 且分量在 `[-1,1]`；两个专家必须不同；系数与
专家一一对应；`error_cap` 严格为正。`/batch` 返回的 `usage.cross_bytes_used`
即按实际传输二进制正文统计的跨卡字节，`cross_transfers` 给出每条跨卡流的
编码（`fp32`/`int8`）与字节数。

## 本地试跑（无 Docker）

```bash
# 依赖装到独立目录（系统 Python 受 PEP 668 限制时）
python3 -m pip install --target /tmp/pylibs -r requirements.txt

PYTHONPATH=/tmp/pylibs CARD_ID=A INITIAL_EXPERT=0 \
  python3 -m uvicorn app.worker:app --port 8011
PYTHONPATH=/tmp/pylibs CARD_ID=B INITIAL_EXPERT=1 \
  python3 -m uvicorn app.worker:app --port 8012
PYTHONPATH=/tmp/pylibs \
  WORKER_A_URL=http://127.0.0.1:8011 WORKER_B_URL=http://127.0.0.1:8012 \
  python3 -m uvicorn app.gateway:app --port 8010

PYTHONPATH=/tmp/pylibs python3 -I scripts/demo.py --base http://127.0.0.1:8010
```

## 测试

```bash
PYTHONPATH=/tmp/pylibs python3 -m pytest tests/ -v
```

- `tests/test_planner.py`：规划器纯逻辑（换入/跨卡/省算合法性、每 token 至多
  一省、双限无解、部分交付、重排复用、6 token 性能）。
- `tests/test_quantization_planner.py`：字节口径常量、量化还原与误差界、
  字节额度迫使 int8、cap 过紧拒量化、省算+量化共享 cap、换入/跨卡平局省换入、
  多 token 共享字节额度、重排 `pre_error`、零向量零误差。
- `tests/test_quantization_gateway.py`：网关 + 打桩 worker 的量化端到端流程，
  含 FP32/int8 自动选择、`/batch` 实际字节与逐流明细、409 三限无解零副作用、
  失败后字节/误差保留与重排不重复计费、真实 worker 的量化还原实算与载荷校验。
- `tests/test_gateway_integration.py`：网关 + 打桩 worker 的端到端流程，含
  无解 409、加权求和、成批、跨卡计数、换入失败后省算恢复、余额耗尽标未完成、
  已交付随时可查。

## 实测结果（本地三进程 HTTP 试跑）

- 37 个 pytest 用例全部通过；额外 800 组随机场景的动作流全部满足驻留合法性、
  三限（换入/跨卡/字节）不超标、每 token 至多一省、省算+量化误差合计不超
  cap、字节计数与编码口径一致；`plan_full` 可行时 `plan_partial` 必能全交齐。
- 真实三进程 `scripts/demo.py` 验证：
  - 无解批次返回 `409`，worker 未被触碰，跨卡字节为 0；
  - 正常批次 3 个 token 中专家 0 的三条在同一驻留期成一批实算，加权求和数值
    与独立 NumPy 复算一致，完整计算 token 误差界为 `0`；
  - 字节额度收紧到 15（装不下 16 字节 FP32）时，跨卡输入自动改 int8，实际
    跨卡字节 8（4 字节整数码正文 + 4 字节缩放参数），执行卡还原后实算，
    量化误差界 `0.001877` 且真实逐分量误差均在界内；
  - 注入第一次换入失败后：失败照计、卡 A 驻留保持专家 0，已用跨卡字节与
    量化/省算误差保留，重排用剩余额度救回未完成项，不重复送算、不重复计费。
- worker 单测：模拟换入失败返回 `503`、驻留与成功换入计数不变；对非驻留
  专家送算返回 `409`；量化码越界、`vector`/`quantized` 双载荷均被 422 拦下；
  同一批可混合 FP32 与 int8 输入。

## 余项与设计取舍

- 状态保存在网关进程内存，未做持久化；`/session` 会重置批次，适合演示与单
  节点边缘部署，多副本网关需要外接状态存储。
- 次级优先顺序取「先省换入、再省跨卡、再保原精度、最后省字节」；算齐 token
  数相同时优先用跨卡送算减少换入。若业务更看重跨卡代价，调整
  `app/planner.py` 得分元组第 3~6 分量即可。
- 量化采用对称逐向量方案（每向量一个 FP32 缩放）；如需逐通道缩放或更细粒度
  格式，扩展 `app/quantization.py` 与 worker 的还原分支即可，字节口径在
  同一处统一维护。
- 专家矩阵维度固定为 4 进 3 出（`app/experts.py` 常量），扩展维度只需改常量，
  字节函数随 `DIM_IN` 自动变化。
- 换入失败最多模拟一次（由 `fail_swap_index` 指定）；真实环境若需多次失败
  注入，可把该字段扩展为列表，重排循环已支持按余额反复收敛。
