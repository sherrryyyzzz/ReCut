# 镜外 ReCut 项目知识库

更新于 2026-12-26 · Windows 工作区 `D:\stu` · 项目根目录 `D:\stu\ReCut`

[会话记录](会话记录.md) · [开发地图](开发地图.md) · [使用手册](../../README.md) · [实拍验证计划](../验证计划.md)

## 上次做到哪里

**2026-12-26 · 暗部口型与声音误判双片复测。** [两场放映](../../data/output/voice-stress/index.html) · [60 秒前后对照](../../data/output/voice-stress/review.mp4) · [盲测原机位复盘](../../data/output/voice-stress/blind/review.mp4) · [报告](../暗部口型与声音误判双片复测.md) · [复核](开发地图.md#暗部口型与声音误判双片复测)。

- **本次完成**　改进暗部口型、限制声音误判扩散、补判重复短发言及捕捉短动作。IS1008d 识别 31.47% → 94.03%，跟拍 45.76% → 82.24%，完整反应 0 → 2 / 2。冻结后用新场次 IS1001d 四路独立近景盲测，识别均为 74.57%，跟拍均为 0 / 3.18 秒，完整反应均 2 / 4。两场共四份 96 秒单片、两份同屏及复盘均已导出核验，指定避开机位均未入镜，原声完整。
- **尚未完成**　盲测前后成片相同，五次短接话全漏，66.28 秒漏点头，91.84 秒入镜晚。调优片 C 跟拍下降，中途换镜增加，D 口型中断后仍漏认。保留旧会议回退、设备漂移、手遮嘴、自然度盲评、页面实播、蓝衬衫 62.6–82.2 秒长近景、白衣柔术 8.00–9.10 秒漏人、打码复杂动作提速和待复核画面，工牌暂缓。
- **下一步**　待用户新要求。建议分别检验短接话的局部口型、声音归属和切镜，复盘点头动作漏选与晚切。两场已见结果，只作回归。未排期。

| 想查看 | 入口和上次核验结果 |
| --- | --- |
| 暗部口型双片复测 | [调优同屏](../../data/output/voice-stress/development/comparison.mp4) · [盲测同屏](../../data/output/voice-stress/blind/comparison.mp4) · [分开重测](../../data/output/voice-stress/development/attribution.json) · [盲测核验](../../data/output/voice-stress/blind/validation.json) |
| 独立四机位接话盲测 | [复盘](../../data/output/independent-stress/review.mp4) · [逐段核对](../../data/output/independent-stress/index.html) · [优化前](../../data/output/independent-stress/before.mp4) · [优化后](../../data/output/independent-stress/after.mp4) · [旧片调优](../../data/output/independent-stress/development/comparison.mp4) · [核验](../../data/output/independent-stress/validation.json) |
| 冻结参数盲测 | [放映室](../../data/output/blind-stress/watch.html) · [逐段核对](../../data/output/blind-stress/online/index.html) · [旧版](../../data/output/blind-stress/online/detail/before.mp4) · [新版](../../data/output/blind-stress/online/detail/after.mp4) · [核验](../../data/output/blind-stress/online/detail/validation.json) |
| 独立机位会议 | [回看页](../../data/output/turn-stress/index.html) · [旧版](../../data/output/turn-stress/before.mp4) · [核验](../../data/output/turn-stress/validation.json) · [84 秒辅助对比](../../data/output/turn-stress/studio/comparison.mp4) |
| 线上圆桌对照 | [回看页](../../data/output/dialogue-stress/index.html) · [旧版](../../data/output/dialogue-stress/before.mp4) · [新版](../../data/output/dialogue-stress/after.mp4) · [核验](../../data/output/dialogue-stress/validation.json) |
| 不打码重剪成片 | [避开深色上衣](../../data/output/avoid-stress/after/p1.mp4) · [避开蓝衬衫](../../data/output/avoid-stress/after/p22.mp4) · [避开绿背心](../../data/output/avoid-stress/after/p4.mp4) · [避开米色衬衫](../../data/output/avoid-stress/after/p6.mp4) |
| 低清翻转与贴身打码 | [100 秒对比](../../data/output/grapple-stress/highlights.mp4) · [实测报告](../低清翻转与重返复测.md) · [对照页](../../data/output/grapple-stress/index.html) |
| 五段不同场景实测 | [逐时点评分](../../data/output/scene-stress/scores.json) · [主厨误跟对比](../../data/output/scene-stress/comparison.jpg) · [黑白摔跤保护过大](../../data/output/scene-stress/match.jpg) |
| 同服装离场与重返 | [完整优化版](../../data/output/return-stress/after.mp4) · [优化前](../../data/output/return-stress/before.mp4) · [三组抽样评分](../../data/output/return-stress/scores.json) |
| 连续高速动作 | [约 72 秒对照](../../data/output/motion-stress/index.html) · [32.2 秒短片](../../data/output/motion-stress/highlights.mp4) · [复测报告](../合气道自动打码复测.md) · [可选模型说明](../../models/head/README.md) |
| 会议四人轮换 | [四组 96 秒对照](../../data/output/four-stress/index.html) · [35.2 秒重点对比](../../data/output/four-stress/highlights.mp4) · [复测报告](../四人自动打码复测.md) |
| 实际操作 | [米色衬衫人物的打码设置](http://127.0.0.1:8765/?project=2973817be04144b3&mask=p6) · 工程 `2973817be04144b3`，人物 `p6`。本机服务需已启动 |
| 一分钟以上的真人演示 | [新版米色衬衫成片](../../data/output/four-stress/after/p6.mp4) · [早期固定放映页](http://127.0.0.1:8765/real.html?version=mosaic) · 20 个原镜头全部保留，10 段打码 |
| 跨机位短例子 | [9.6 秒跨机位测试片](../../data/output/Recut-2973817be04144b3-58aa322c.mp4) · 第 2 至 4 秒只有别人，4 秒目标回到画面，5.6 秒切到双人侧机，贴图跟到右侧 |
| 测试与限制 | [四人评分明细](../../data/output/four-stress/scores.json) · 8 份视频共核对 23,040 帧，身份按采样位置评估。旧版和跨机位测试见[打码实测](../自动打码.md) |

这些是上次的结果。运行状态、工程版本、打开的页面和未保存编辑每次都要重新确认。不要根据旧记录刷新有未应用操作的页面。

## 用户在意什么

- **参赛目标**　围绕“有人不愿出镜，活动视频怎样继续讲好原来的故事”做软件作品。用户希望按全国一等奖的水平打磨，缺少专用硬件。最初的[比赛通知](https://www.swcontest.com.cn/information?activeTab=notice&detailId=ef2dd6e5092b4d18854cb78f7bb43fcf)仅供追溯，涉及规则与日期时重新核实。
- **优先顺序**　提高真人自动识别率、换镜自然度和音画连续性，尽量减少人工操作。工牌方向暂缓，已有声音、文字复检能力保留。
- **演示偏好**　用有难度的真人素材，主展示至少一分钟。短片用于说明单个功能。用户希望直接看效果，优先给可打开的工作台、成片和实际结果。
- **剪辑体验**　人物在说话时切走可能显得突兀。让用户选择自动打码、自动避开或适合的裁切，保留手动纠错能力。打码只处理画面，保留讲话要选「沿用主片声音」并核对原声。
- **工作环境**　代码、模型参数、依赖和可控缓存留在本项目内，尽量不占 C 盘。默认用中文沟通。用户新指令可更新这些偏好。

## 接续和更新

1. 会话开始先读本页和[会话记录](会话记录.md)最新一条。按关键词查旧记录，再按需读源文件。用户已说明的背景无需重复询问。
2. 以本次明确要求为先。历史数据与当前代码、文件或工程不符时，查清后更正快照。建议、测试假设和已完成结果分开写。
3. **每次任务收尾自动更新，无需用户提醒。** 主助手在完成、暂停或遇到阻塞时，先回读最新记录，保留仍有效的未完成事项。在最终回复前更新本页日期及「上次做到哪里」，并在[会话记录](会话记录.md)顶部新增一条，保留旧记录。同一任务的连续补充可合并，避免重复。涉及路径或运行方法变更时同步更新[开发地图](开发地图.md)。
4. 首页写简要状态，记录写具体结果和证据。写完回读两处，确认三项齐全、状态一致。若无法写入，在回复中说明原因并给出三项摘要。
5. 只保存项目相关摘要和文件入口，避免复制整段聊天、个人资料、密钥、原始影像、声音样本或人脸特征。库中没有备份素材、数据库和未保存的界面操作。

### 每次交接的格式

标题用本地日期和任务名称。每项都要填写，用户未安排的建议应明确标出。

- **本次完成**　做了什么，产物在哪里，验证了什么，哪些结论尚未验证。
- **尚未完成**　还有哪些任务、阻塞原因和需要保留的进度。没有就写「无」。
- **下一步**　准备先做什么、从哪里继续、怎样判断完成。若没有后续安排就写「待用户新要求」。

从其他目录开启会话时，可直接说「请读取 D:\stu\ReCut\docs\知识库\README.md 和最新会话记录，接着做镜外 ReCut」。
