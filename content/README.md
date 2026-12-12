# 内容配置目录（`content/`）编写规范

本目录存放游戏的所有结构化内容配置（人设卡、事件表、数值表等），全部受 `scripts/check` 和 CI 自动校验。

## 人设卡编写铁律（PR 评审必查）

1. **剧情秘密绝不能写进人设卡**：人设卡内容会直接进入大脑/嘴巴的 `system` 提示词。任何涉及剧透、隐藏黑历史、未解锁条件的具体秘密，**只能通过运行时的 `allowed_facts` 传入大脑**。人设卡里最多写“知道课题组不少黑历史”，严禁写出具体内幕，否则事实白名单形同虚设。
2. **禁止使用真实高校名、真实教师/个人姓名**：所有学校、学院、人物、企业、期刊名称必须虚构。
3. **中性 `fallback_intent`**：每张人设卡必须声明一个中性、不让步的 `fallback_intent`（如导师用 `deflect`，师姐用 `practical_advice`），禁止设为 `conditional_accept`、`acknowledge`、`reveal_fact` 等让步或泄密类意图。
4. **多版本共存**：人设卡文件严格命名为 `content/personas/<persona_id>.v<version>.json`；升级版本时新增文件、保留旧版，运行时按 `persona_ref`（`<persona_id>@<version>`）精确加载，绝不隐式取最新版。
5. **考卷零污染**：`sample_dialogues`、`catchphrases`、`fallback_lines` 严禁复用或抄录 `ai/eval/` 中的考卷题目（CI 自动查重）。
