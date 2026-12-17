# PerCounter 2.0 集成步骤

接手目录为仓库根目录下的 `.claude/worktrees/integrate-percounter-v2/`，分支为 `integrate/percounter-v2`。用户将在推送和提 PR 前 review 本地集成结果，必要时自行修改。

`upstream` 指官方仓库 `hw-native-sys/simpler`，`origin` 指自己的仓库 `deciding/simpler-percounter`。最终 PR 的目标分支是官方的 `a5-dynamic-scheduler`。

1. [x] 备份旧版。从官方 `upstream/a5-dynamic-scheduler` 的 `5ae08bc2a62c372c1278e8f1b495c06153b492bc` 创建 tag `a5-dynamic-scheduler-before-v2`，推到 `origin`。已从远端读回并核对提交。
2. [x] 从同一提交创建本地 `integrate/percounter-v2`，使用独立 worktree。2026-12-17 按要求停在此处。后续发布该分支时，远端使用 `origin/integrate/percounter-v2`。
3. [x] 通过 `8b7f5798a` 合入开始集成时最新的 `upstream/main`（`629031137`）。新版 Lib B8 replay 在派发前校验各 chip callable 的身份（#3330）。固定放置工具（#3368）使用校验通过的单卡 PerCounter L2 采集，按实际物理 lane 顺序求下界。两项迁移的 CPU 测试通过。该版本的动态领取路径不支持 L2 采集，其实际放置下界仍不可测。
4. [ ] 源代码已通过 `83e0c4129` 合入 `percounter-v2-main-lowlat` 的提交 `58ffe99bb`，低时延工作树的未提交实验留在原处。默认构建使用 HBG Calendar，设置 `SIMPLER_BUILD_PERCOUNTER=1` 可同时构建 PerCounter。同一对 A5 物理卡上的 DS4.1 lowlat 正确性和性能对照已完成。EP2 动态领取的常规运行连续两次超时，性能验收尚未通过。
5. [ ] 用户完成本地 review 并确认发布后，将集成分支推到 `deciding/simpler-percounter:integrate/percounter-v2`，向 `hw-native-sys/simpler:a5-dynamic-scheduler` 开英文 PR，跑 CI。采用 merge commit 保留 main 的合并历史，由维护者决定合入。

### 已核验的集成结果

- 在 `83e0c4129` 上，Calendar C++ 执行测试通过 68 项，PerCounter 通过 98 项。Python 定向测试通过 129 项，跳过 1 项，另有 10 项未选取。
- 两套运行时均完成 A5 模拟器与真机目标构建。按真机 release 编译参数生成的 24 份 bitcode 经匹配版本的 LLVM 读取并扫描，均未触发仓库的 A5 IR 检查规则。
- DS4.1 lowlat 双卡用例的共享提交入口在此版本的准入规则下使用固定放置。其计时衡量两套运行时执行同一工作负载的差异。验证动态领取的性能还需独立用例，并核对实际入池和领取记录。

### DS4.1 lowlat 双卡对照

两组均运行提交 `83e0c4129`，使用物理卡 4、5 和同一份 chip callable（SHA-256 为 `1450d1f515cb6e9f646903553b651a7280d3fe83e109e0f57378e4ff6dff6e51`）。关闭 PGO，使用 L0 计时。两组均通过 6 轮输出校验与双卡启动同步校验。剔除第 1 轮预热，每轮取两个 rank 中较大的耗时，单位为毫秒。

| 运行时 | 设备耗时中位数 | 设备耗时均值 | AICore 耗时中位数 | AICore 耗时均值 |
| --- | ---: | ---: | ---: | ---: |
| HBG Calendar | 7.439 | 7.481 | 7.361 | 7.363 |
| PerCounter（固定放置） | 7.414 | 7.415 | 7.367 | 7.366 |

### A5 真机交接（2026-12-17）

A5 上的个人实验目录为 `~/pcv2-integrated-83e0c4129`，Python 环境为其中的 `simpler/.venv`。以下作业均使用物理卡 4、5，可用 `task-submit --status <作业号>` 和 `task-submit --log <作业号>` 查询。

| 作业 | 用例和验证目标 | 作业号 |
| --- | --- | --- |
| Calendar 计时 | 低时延双卡，PGO 关闭，6 轮中去掉首轮，按每轮较慢的 rank 计时 | `task_20261217_174419_40411455747` |
| PerCounter 计时 | 同一份低时延输入、同一对卡、同样的启动对齐与校验 | `task_20261217_174334_395507429321` |
| EP2 夹具首试 | 旧 PyPTO 夹具写入已移除的 `CallConfig.aicpu_thread_num`，派发前中止 | `task_20261217_175222_70618414591` |
| PerCounter 领取核验 | 夹具适配当前接口后，双卡输出校验通过并观测到实际换核 | `task_20261217_182049_32190520055` |
| Calendar EP2 对照 | 4 轮预热，15 轮计时，完成模型原生数值校验 | `task_20261217_182908_131752128722` |
| PerCounter EP2 首次常规计时 | 第 2 次派发在两端报告 `SCHEDULER_TIMEOUT`，没有完整计时结果 | `task_20261217_182942_139024120225` |
| PerCounter EP2 固定放置对照 | 同一份二进制、同一对卡，撤掉领取合同，4 轮预热和 15 轮计时均完成 | `task_20261217_183533_21359227487` |
| PerCounter EP2 原配置复测 | 恢复相同领取合同，关闭审计，第 2 次派发再次在两端超时 | `task_20261217_183533_21353523006` |

EP2 使用同一份由 177 个子内核组成的 DSpark 模型产物。两端实际注册的 callable 指纹均为 `229e12a41c780f26`。离线准入工具在每个 rank 的 559 次调用中标识出 195 次候选，逐调用判断见实验目录的 `ep2/recheck.RHL2ho/admission/decisions.json`。两个 rank 分别记录了 5 次有动态领取审计的派发。每次每个 rank 入池 453 个 AIC block、3,226 个 AIV block，分别有 8–19 和 25–45 个 block 换核，无效领取为 0。MIX 入池数为 0。原生模型校验覆盖 drafter HC 输出、48 行验证输出以及每个 rank 接受的 token。

**EP2 动态领取超时阻塞发布。** 启用领取合同并关闭审计时，EP2 两次都在 `dispatch_id=2` 出现 `SCHEDULER_TIMEOUT`（运行时 -100，AICPU 507018）。两张卡的 Host 日志均有记录。失败没有产生可用的动态性能数据。审计通过、Calendar 对照通过、同一 PerCounter 二进制的固定放置对照通过；这三组的五项模型输出摘要逐项相同。现有日志未定位到等待的具体任务，动态路径也没有可用的 L2 放置下界。后续需要定位超时并在同一配置下重做动态计时。
