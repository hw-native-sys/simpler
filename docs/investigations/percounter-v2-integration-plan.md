# PerCounter 2.0 集成步骤

接手目录为仓库根目录下的 `.claude/worktrees/integrate-percounter-v2/`，分支为 `integrate/percounter-v2`。用户将在推送和提 PR 前 review 本地集成结果，必要时自行修改。

`upstream` 指官方仓库 `hw-native-sys/simpler`，`origin` 指自己的仓库 `deciding/simpler-percounter`。最终 PR 的目标分支是官方的 `a5-dynamic-scheduler`。

1. [x] 备份旧版。从官方 `upstream/a5-dynamic-scheduler` 的 `5ae08bc2a62c372c1278e8f1b495c06153b492bc` 创建 tag `a5-dynamic-scheduler-before-v2`，推到 `origin`。已从远端读回并核对提交。
2. [x] 从同一提交创建本地 `integrate/percounter-v2`，使用独立 worktree。2026-12-17 按要求停在此处。后续发布该分支时，远端使用 `origin/integrate/percounter-v2`。
3. [x] 通过 `8b7f5798a` 合入开始集成时最新的 `upstream/main`（`629031137`）。新版 Lib B8 replay 在派发前校验各 chip callable 的身份（#3330）。固定放置工具（#3368）使用校验通过的单卡 PerCounter L2 采集，按实际物理 lane 顺序求下界。两项迁移的 CPU 测试通过。该版本的动态领取路径不支持 L2 采集，其实际放置下界仍不可测。
4. [ ] 合入本地 `percounter-v2-main-lowlat` 已确认的提交 `58ffe99bb`。逐项对照新版 HBG 和 PerCounter 自有覆盖文件，验证默认使用 Calendar、显式开启可构建 PerCounter，完成 A5 双卡正确性与性能对照。低时延工作树的未提交实验另行决定。
5. [ ] 用户完成本地 review 并确认发布后，将集成分支推到 `deciding/simpler-percounter:integrate/percounter-v2`，向 `hw-native-sys/simpler:a5-dynamic-scheduler` 开英文 PR，跑 CI。采用 merge commit 保留 main 的合并历史，由维护者决定合入。
