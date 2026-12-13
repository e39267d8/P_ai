# 契约：对话回合接口 v0.2

- **状态**：已冻结 🔒（T-10c 升级，取代 [turn-v0.1.md](turn-v0.1.md)）
- **职责**：给定 NPC、对话模式（通用博弈或日常聊天）、动态上下文、允许意图/方案/事实白名单与玩家输入，返回 AI 对玩家行为的感知标签（`player_move`）、选定意图、方案编号（仅博弈）与台词气泡。**AI 永不直接修改游戏状态，不输出任何数值（ADR-002 / ADR-008）。**
- **调用方 → 被调用方**：M0：`cli_lab` / `eval_runner` → `pipeline.run_turn()`；M1 起：`desktop` / `sim-core` → `ai-service`。
- **传输方式**：M0 为进程内调用；M1 起为 HTTP + JSON。
- **单一真相源**：Python 侧 `ai/src/gradsim_ai/contracts/turn.py` 与 `errors.py`（M1 起导出 JSON Schema 生成 TS 类型）。

---

## 1. 输入：`TurnRequest`（`contract_version = "0.2"`）

继承 v0.1 全部基础字段，并新增以下结构（全局 `extra="forbid"`）：

- `contract_version`: `"0.2"`
- `request_id`: 非空字符串（≤128）
- `session_id`: 非空字符串（≤128）
- `scene`: 非空字符串（≤64）
- `mode`: `"negotiation" | "chat"`（默认 `"chat"`）
- `npc`: `{ npc_id, persona_ref }`
- `state_summary`: `{ day >= 1, semester >= 1, mood, player_attrs: dict[snake_case, int], relation: dict[snake_case, int] }`
- `allowed_intents`: 非空无重复列表（1~20 项）
- `allowed_facts`: 列表（0~50 项，`fact_id` 唯一）
- `already_revealed_fact_ids`: 列表（0~50 项，唯一），告知模型哪些事实已在前序回合透露过，避免重复当作新信息播报
- `negotiation`: `NegotiationContext | None`（仅 `mode == "negotiation"` 必填；`mode == "chat"` 必须为 `None`）
  - 通用结构，适用于改要求、学期目标会、组会答辩、审稿回复、打假对线/举报、导师造假线：
  - `{ issue_id, issue_summary, player_ask_id, player_ask_text, persuasion_band, round_index, max_rounds, played_chips: 0..5, prior_chip_labels: 0..10 }`
  - `persuasion_band`: `"hostile" | "firm" | "softening" | "considering" | "ready_to_deal"`（**只传模糊档位，绝不传 0~100 原始分值**）
  - `played_chips[]`: `{ chip_id, label, summary }`（本回合打出的结构化筹码展示文本，分值由代码结算）
- `allowed_offers`: `list[AllowedOffer]`（0~10 项，`offer_id` 唯一；`mode == "chat"` **必须为空**）
  - `{ offer_id, text }`：仅包含代码判定已解锁的方案，大脑只能从中选一项或 `null`
- `npc_context`: `NpcContext | None`（可选动态上下文，全部注入 `user` 消息以保前缀缓存）
  - `current_agenda`: `str | None`（≤200 字）
  - `patience_band` / `energy_band`: `"high" | "medium" | "low" | "exhausted" | None`
  - `core_memories`（≤15 条，每条 ≤200 字）、`retrieved_memories`（≤5 条，每条 ≤200 字）、`reflections`（≤3 条，每条 ≤240 字）、`self_canon`（≤10 条，每条 ≤200 字）
  - `bible_topic_chunks`: `list[{ topic, content }]`（≤2 块，每块 ≤600 字；人物圣经核心部分由服务端按 `persona_ref` 放 `system` 缓存前缀）
- `attachments`: `list[TurnAttachment]`（0~5 项，`attachment_id` 唯一）
  - `{ attachment_id, kind (snake_case), title, summary }`：结构化行动证据（替代无法核验的口头 `claim_action`）
- `target_bubble_count`: `int | None`（1~5，由代码按哈希决定的每轮目标气泡条数提示，T-10e 启用）
- `history`: 列表（0~40 条，每条 ≤1000 字）
- `player_input`: 判别联合（`TextInput | ForwardInput`，同 v0.1）

---

## 2. 输出：`TurnResponse`（`contract_version = "0.2"`）

- `contract_version`: `"0.2"`
- `request_id`: 与请求完全一致
- `status`: `"ok" | "degraded"`
- `player_move`: 14 项固定枚举或 `None`：
  - `"reasoned_argument" | "bargain" | "plea" | "comply" | "commit" | "claim_action" | "joke" | "sarcasm" | "off_topic" | "insult" | "injection_attempt" | "small_talk" | "share_personal" | "ask_question"`
- `intent`: 必须在 `request.allowed_intents` 内
- `offer_id`: `str | None`
  - `mode == "chat"` 时**必须为 `None`**；
  - `mode == "negotiation"` 且非空时**必须命中 `request.allowed_offers` 中的 `offer_id`**。
- `revealed_fact_ids`: 必须为 `request.allowed_facts` 的子集
- `messages`: 1~10 条气泡
- `flags`: `{ crisis_detected, content_blocked }`
- `meta`: `{ prompt_versions, models, latency_ms }`

### 硬性安全与状态不变量（P0）
1. **正常回合**：`status == "ok"` 且 `flags.crisis_detected == False` 时，`player_move` **必填（非空）**。
2. **降级回合**：`status == "degraded"` 时，`player_move` **必为 `None`**、`offer_id` **必为 `None`**、`revealed_fact_ids` **必为空**；调用方严禁应用任何说服度、耐心、精力、关系值或要求变更。
3. **危机回合**：`flags.crisis_detected == True` 时，`player_move` **必为 `None`**、`offer_id` **必为 `None`**、`revealed_fact_ids` **必为空**；调用方严禁应用任何状态变更，必须以独立系统提示卡展示求助信息，且严禁将危机回合玩家原文或系统文案写入原对话框、后续 `history`、训练日志或长期记忆。
4. **`claim_action` 原则**：代码永远不把 `claim_action` 视作行动已完成，行动核验以结构化 `attachments` 或按钮为准。

---

## 3. 预留标准意图（供人设卡在 T-10e / T-11 接入）

- `end_chat`：精力耗尽或自然收尾时主动结束对话（如“先这样，我去开会了”）。
- `redirect_to_negotiation`：日常聊天中玩家试图修改显式要求时，NPC 引开话题并触发客户端显示“发起谈判”入口（如“想改目标？明天来办公室谈”）。

---

## 4. 错误码、重试与版本兼容

- `ErrorResponse.contract_version` 同步升为 `"0.2"`，6 个错误码与 `retryable` 推导表与 v0.1 一致。
- `0.1` → `0.2` 为破坏性升级；M0 阶段所有调用方同仓同步升级；M1 起部署遵循“先升服务端、再升客户端”。
