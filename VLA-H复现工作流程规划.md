# VLA-OS / Hierarchical VLA 复现工作流程规划

> 目标：先复现一个**可观测、可运行、可扩展**的 Hierarchical VLA（VLA-H）manipulation baseline，再在此基础上逐步接入 VLN、last-mile navigation、failure recovery 等模块，形成后续可发论文项目的实验平台。

---

## 0. 总体定位

这项复现工作不应该一开始追求完整复现 VLA-OS 论文所有 benchmark、所有模型尺寸、所有 planning representation 和最终成功率。更合理的目标是：

```text
数据集样本 → high-level planner → low-level action head → simulator rollout → 视频与日志
```

也就是先跑通 VLA-H 的核心闭环：

```text
obs + language → high-level plan
obs + proprioception + plan → action chunk
action chunk → simulation environment
```

完成这个闭环之后，它可以作为：

1. VLN+A / mobile manipulation 项目的 manipulation backend；
2. failure-aware VLA-H 的 baseline；
3. last-mile navigation 与操作位姿选择模块的后端执行器；
4. 后续论文实验中的可控平台。

---

## 1. 最终想得到什么结果？

### 1.1 代码级结果

至少要能做到：

```text
- dataloader 能正常输出 batch
- model forward 能跑通
- loss 能下降
- checkpoint 能保存和重新加载
- 单步 inference 能输出 plan 和 action chunk
```

### 1.2 可视化调试结果

应该保存并查看：

```text
- 当前 observation 图像
- high-level planner 输出的 plan
- low-level action head 输出的 action chunk
- ground-truth action chunk
- action prediction error
- 每一步执行后的环境画面
```

建议产物：

```text
debug_outputs/
├── dataset_sample_visualization.png
├── plan_visualization_step_000.png
├── action_trace.csv
├── plan_trace.json
├── rollout_success.mp4
├── rollout_failure.mp4
└── failure_log.json
```

### 1.3 仿真图形化结果

最终应该能看到一个仿真视频：机械臂在 LIBERO / RoboMimic / FurnitureBench 等环境里，根据语言指令和视觉观察执行操作。

典型流程：

```text
env.reset()
    ↓
获得 obs: image, proprioception, instruction
    ↓
high-level planner 生成 plan
    ↓
low-level action head 生成 action chunk
    ↓
env.step(action)
    ↓
env.render()
    ↓
保存视频帧
```

视频里最好叠加调试信息：

```text
Task: put the cream cheese box in the basket
Plan: pick cream cheese box
Step: 14
Gripper: close
Success: false / true
```

---

## 2. 推荐的复现边界

### 2.1 不建议一开始做的事情

```text
- 不要从零训练 VLM backbone
- 不要直接训练 3B / 7B VLA
- 不要一开始就复现所有 benchmark
- 不要一开始就做 L + V + IF 全 planning representation
- 不要一开始就把 VLN、VLA、last-mile、failure recovery 全部接起来
- 不要以论文级成功率为第一阶段目标
```

### 2.2 建议第一阶段做的事情

```text
- 使用 0.5B backbone 或官方 pretrained checkpoint
- 优先使用 LIBERO 这类相对轻量的 manipulation benchmark
- 优先跑 visual planning 或 image foresight planning
- 先用 ground-truth plan 训练 low-level action head
- 再替换成 predicted plan
- 最终保存 rollout 视频和完整日志
```

### 2.3 推荐最小闭环

```text
LIBERO 一个任务
    ↓
读取 demonstration
    ↓
可视化 image / action / plan label
    ↓
训练或加载 high-level planner
    ↓
训练 low-level action head
    ↓
rollout 生成视频
```

---

## 3. VLA-H 模块结构理解

Hierarchical VLA 可以拆成两层：

```text
High-level planner:
    输入: image + language instruction
    输出: plan representation

Low-level action head:
    输入: image + proprioception + plan representation
    输出: action chunk
```

完整结构：

```text
Image observation + Language instruction
        ↓
High-level VLM + Planning Head
        ↓
Plan representation
        ↓
Low-level Action Policy
        ↓
Action chunk
        ↓
Simulator / robot controller
```

其中 plan representation 可以是：

```text
1. Language reasoning
   例如 task decomposition / subtask / move reason

2. Visual reasoning
   例如 bbox / affordance / end-effector flow / location tokens

3. Image foresight
   例如未来 K 步的 goal image
```

对当前复现而言，推荐优先顺序：

```text
visual reasoning > image foresight > language reasoning
```

原因：visual / image-based planning 更容易和低层动作、目标位置、affordance、last-mile navigation 对接；language reasoning 更长、更慢，也更容易出现 grounding 问题。

---

## 4. 文件结构与模块关系

以 VLA-OS 类仓库为例，一般文件结构可以理解为：

```text
VLA-OS/
├── Qwen/
│   └── Qwen tokenizer / config，不是完整模型权重
│
├── commands/
│   └── 启动脚本，例如 train_vla.sh / pretrain_vlm.sh
│
├── config/
│   └── yaml 配置，决定 benchmark、模型范式、head、batch size、checkpoint 等
│
├── scripts/
│   └── 数据转换、planning label 生成、预处理脚本
│
├── utils/
│   └── 通用工具函数
│
└── vlaos/
    ├── datasets/
    │   └── 数据读取、batch 构造、RLDS / LIBERO 数据处理
    │
    ├── models/
    │   └── VLM backbone、planning head、action head、VLA-A/I/H 模型
    │
    ├── training/
    │   └── trainer、loss、optimizer、checkpoint、训练循环
    │
    └── overwatch/
        └── logging / monitor 相关
```

核心连接关系：

```text
commands/train_vla.sh
        ↓
读取 config/*.yaml
        ↓
vlaos/training 构造 trainer
        ↓
vlaos/datasets 提供 batch
        ↓
vlaos/models 构造 backbone + heads
        ↓
计算 loss
        ↓
保存 checkpoint
```

---

## 5. 复现工作阶段规划

## 阶段 0：环境和仓库确认

### 目标

确认代码可以 import，依赖可以安装，数据路径和 checkpoint 路径清楚。

### 操作

```bash
git clone https://github.com/HeegerGao/VLA-OS.git
cd VLA-OS
conda create -n vla python=3.10
conda activate vla
```

然后按仓库 README 安装依赖，包括 PyTorch、LIBERO、dlimp、flash-attn、requirements 等。

### 检查项

```text
- python 能 import vlaos
- 能找到 config/libero 相关配置
- 能找到 commands/train_vla.sh
- 数据集路径明确
- pretrained VLM checkpoint 路径明确
```

### 产出

```text
notes/environment_setup.md
notes/repo_structure.md
notes/checkpoint_paths.md
```

---

## 阶段 1：数据集读取与可视化

### 目标

弄清楚一个训练 batch 到底包含什么。

### 必查内容

打印并记录：

```python
batch.keys()
batch["images"].shape
batch["proprio"].shape
batch["actions"].shape
batch["language"或者"instruction"]
batch 中 planning label 的字段和 shape
```

### 需要理解的字段

```text
image:
    当前观察图像，可能有多视角或历史帧

language:
    任务自然语言指令

proprioception:
    机器人自身状态，例如末端位姿、关节状态、夹爪状态

action:
    demonstration 中的真实动作标签，通常是 delta end-effector pose + gripper

planning label:
    language reasoning / visual reasoning / image foresight 等
```

### 可视化任务

从一条 demonstration 中保存：

```text
- 当前图像
- 语言任务
- action chunk 曲线
- gripper open/close 变化
- bbox / affordance / goal image 等 planning label
```

### 产出

```text
outputs/stage1_dataset/
├── sample_000_rgb.png
├── sample_000_goal_image.png
├── sample_000_plan_overlay.png
├── sample_000_action_plot.png
└── batch_schema.md
```

### 阶段成功标准

```text
- 能解释 batch 里每个字段是什么
- 能知道 action 的维度和物理含义
- 能把 plan label 画出来或打印出来
- 能确认 action normalization / unnormalization 的位置
```

---

## 阶段 2：先跑 ActionOnly / Integrated VLA

### 目标

先跑通基础训练链路，不直接上 VLA-H。

### 为什么先做这一步？

Hierarchical VLA 通常不是从零一步训练完成，而是先需要 high-level planner / Integrated VLA checkpoint，再训练 low-level action policy。

所以更稳妥的顺序是：

```text
ActionOnly / Integrated forward
        ↓
small overfit
        ↓
checkpoint save/load
        ↓
再进入 VLA-H
```

### 建议任务

先用 LIBERO 的一个小任务或少量 trajectory。

### small overfit test

只取很少数据，例如：

```text
10 条 trajectory
或 50 个 batch
```

目标不是泛化，而是让训练 loss 明显下降。

### 产出

```text
outputs/stage2_train_base/
├── loss_curve.png
├── train_log.txt
├── small_overfit_checkpoint.pt
└── forward_debug.md
```

### 阶段成功标准

```text
- model forward 能跑通
- loss 能下降
- checkpoint 能保存和重新加载
- 同一 batch 上 overfit 后 prediction error 明显下降
```

---

## 阶段 3：训练或加载 high-level planner

### 目标

让模型能够从 image + language 产生 plan representation。

### 推荐优先版本

```text
第一优先：visual planning
第二优先：image foresight planning
第三优先：language planning
```

### 训练策略

推荐从轻到重：

```text
方案 A：直接使用 ground-truth plan
    用来先训练 low-level action head，隔离 planner 错误

方案 B：冻结 VLM backbone，只训练 planning head
    适合 4×4090

方案 C：离线缓存 VLM features，再训练小 planner
    显存更低，调试更方便

方案 D：LoRA / adapter 微调 VLM planner
    较完整，但更复杂

方案 E：全参数训练 VLM planner
    不建议当前阶段做
```

### 需要可视化的东西

```text
- 当前图像
- planner 预测的 bbox / affordance / loc tokens
- image foresight 预测的 goal image
- ground-truth planning label
- prediction 是否指向正确目标
```

### 产出

```text
outputs/stage3_planner/
├── planner_loss_curve.png
├── planner_prediction_samples/
│   ├── sample_000_pred_plan.png
│   ├── sample_000_gt_plan.png
│   └── sample_000_compare.png
└── planner_checkpoint.pt
```

### 阶段成功标准

```text
- planner 能输出非随机 plan
- visual plan 能大致落在目标物体或合理区域
- image foresight 能接近未来目标状态
- 能保存 plan_trace.json
```

---

## 阶段 4：训练 low-level action head

### 目标

训练低层动作生成器：

```text
obs + proprioception + plan → action chunk
```

### 训练输入

建议先使用 ground-truth plan：

```text
image
proprioception
ground-truth plan
action label
```

之后再切换为 predicted plan：

```text
image
proprioception
planner predicted plan
action label
```

这样可以区分问题来源：

```text
如果 ground-truth plan 下也学不好：
    问题在 low-level action learning / action normalization / model architecture

如果 ground-truth plan 学得好，但 predicted plan 下失败：
    问题在 planner 质量或 plan-policy interface
```

### loss

常见选择：

```text
- L1 action loss
- MSE action loss
- flow matching loss
```

第一版建议优先使用最简单、最稳定的 action imitation loss。

### 产出

```text
outputs/stage4_low_level/
├── action_loss_curve.png
├── action_prediction_error.csv
├── low_level_action_head_checkpoint.pt
├── action_trace_teacher_forcing.csv
└── action_trace_predicted_plan.csv
```

### 阶段成功标准

```text
- 在小数据上能 overfit
- action prediction error 明显下降
- 输出 action chunk shape 正确
- gripper action 不是随机开合
- action unnormalization 后能被 simulator 接收
```

---

## 阶段 5：闭环 simulator rollout

### 目标

让 VLA-H 在仿真环境里闭环执行任务，并保存视频。

### 基本 rollout 伪代码

```python
env = make_env(task_name)
obs = env.reset()
frames = []
logs = []

for t in range(max_steps):
    image = obs["image"]
    proprio = obs["proprio"]
    instruction = obs["instruction"]

    plan = high_level_planner(image, instruction)
    action_chunk = low_level_policy(image, proprio, plan)

    # 可以只执行 action_chunk 的前 1 步或前 k 步
    action = action_chunk[0]
    obs, reward, done, info = env.step(action)

    frame = env.render()
    frames.append(frame)

    logs.append({
        "step": t,
        "plan": serialize(plan),
        "action": action.tolist(),
        "reward": reward,
        "done": done,
        "info": info,
    })

    if done:
        break

save_video(frames, "rollout.mp4")
save_json(logs, "rollout_log.json")
```

### 需要保存的结果

```text
outputs/stage5_rollout/
├── rollout_success_001.mp4
├── rollout_failure_001.mp4
├── rollout_log_001.json
├── plan_trace_001.json
├── action_trace_001.csv
└── metrics.csv
```

### 阶段成功标准

```text
- simulator 能正常 reset / step / render
- model 输出 action 能被 env.step 接收
- 能保存完整 mp4
- 能记录每一步 plan 和 action
- 至少能看到机械臂发生合理运动
```

注意：第一版不要求高成功率。先要求系统闭环跑通。

---

## 阶段 6：结果分析与 failure taxonomy

### 目标

不仅看成功率，还要分析失败发生在哪里。

### 失败类型建议分类

```text
Planner failure:
    - 目标物体识别错
    - plan 指向错误区域
    - subtask 顺序错误

Plan-policy interface failure:
    - plan 合理，但 low-level policy 没有正确利用
    - visual token / goal image 编码不稳定

Action failure:
    - 没接近目标
    - 夹爪提前闭合或没有闭合
    - 放置位置偏差
    - 物体被推走

Environment / data failure:
    - action normalization 错误
    - camera view 不匹配
    - train/test distribution shift

Closed-loop failure:
    - 一开始偏一点，后续误差不断积累
    - 模型不会自我纠正
```

### 产出

```text
outputs/stage6_analysis/
├── success_rate_table.csv
├── failure_cases.md
├── failure_taxonomy.json
├── representative_success.mp4
├── representative_failure.mp4
└── next_steps.md
```

### 阶段成功标准

```text
- 能区分 planner 错误和 low-level policy 错误
- 能找出主要失败模式
- 能为后续论文方向提出明确问题
```

---

## 6. 后续接入 VLN 的路线

复现 VLA-H 后，不要立即端到端训练 VLN+VLA。推荐逐步接入。

## 6.1 第一版：oracle navigation

让环境直接把机器人放到目标附近。

```text
oracle target vicinity
        ↓
VLA-H manipulation
```

目的：先验证 manipulation backend。

## 6.2 第二版：last-mile pose selection

加入一个 manipulation-aware base pose 选择模块。

```text
目标物体附近
        ↓
local RGB-D / point cloud
        ↓
last-mile affordance module
        ↓
选择 manipulation-ready base pose
        ↓
VLA-H manipulation
```

核心思想：导航成功不等于操作成功，机器人必须停在机械臂可操作的位置。

## 6.3 第三版：接入 global VLN / ObjectNav

```text
language instruction
        ↓
VLN / ObjectNav
        ↓
目标附近
        ↓
last-mile affordance
        ↓
VLA-H manipulation
```

第一版 VLN 可以先用：

```text
- oracle shortest path
- classical navigation
- ObjectNav baseline
- 现成 VLN model
```

不建议第一版就训练自己的 VLN foundation model。

## 6.4 第四版：failure monitor / recovery

完整系统加入失败检测：

```text
VLN → last-mile → VLA-H → monitor
                              ↓
                         success / recovery
```

monitor 判断：

```text
- 是否到达目标附近
- 目标是否可见
- 当前 base pose 是否可操作
- 抓取是否成功
- 是否需要重新规划
```

---

## 7. 后续论文方向

完成上述复现后，可以发展成以下方向。

## 7.1 Failure-aware Hierarchical VLA

研究问题：

```text
VLA-H 在执行中间失败时，如何检测并恢复？
```

方法可能包括：

```text
- plan-execution consistency monitor
- visual progress verifier
- recovery trigger
- corrective replanning
```

实验比较：

```text
ActionOnly-VLA
Integrated-VLA
VLA-H baseline
VLA-H + oracle replan
VLA-H + learned monitor / recovery
```

## 7.2 Manipulation-aware VLN

研究问题：

```text
VLN 走到目标附近，不等于机械臂能完成操作。
如何选择适合后续操作的 final base pose？
```

方法可能包括：

```text
- local affordance map
- manipulation-ready pose prediction
- arm reach / obstacle-aware last-mile navigation
```

## 7.3 Efficient VLA-H

研究问题：

```text
在 4×4090 级别资源下，如何用冻结 VLM + 小 planning head + 小 action head 接近 VLA-H 性能？
```

实验指标：

```text
- success rate
- trainable parameters
- GPU memory
- training time
- inference latency
```

---

## 8. 4×4090 下的推荐策略

4×4090 的主要限制不是总算力，而是单卡 24GB 显存。因此建议：

```text
- 使用 0.5B backbone
- 冻结 VLM backbone
- 只训练 planning head / action head / adapter
- 优先 LIBERO 小任务
- batch size 小，配合 gradient accumulation
- 必要时使用 gradient checkpointing
- 不做 3B / 7B 全参数训练
- 不做从零 VLM 训练
```

推荐训练路线：

```text
1. 先跑 dataloader 和 visualization
2. small overfit ActionOnly / Integrated
3. 使用 ground-truth plan 训练 low-level action head
4. 冻结 VLM 训练 visual planner
5. 替换成 predicted plan 做 rollout
6. 保存视频和日志
```

---

## 9. 阶段性时间安排建议

如果以较高强度推进，可以按 6 周安排。

### Week 1：环境和数据

```text
- 安装环境
- 下载最小数据集
- 跑通 dataloader
- 可视化样本
- 记录 batch schema
```

### Week 2：基础模型训练链路

```text
- 跑 ActionOnly / Integrated forward
- 做 small overfit
- 保存 loss curve 和 checkpoint
```

### Week 3：high-level planner

```text
- 选择 visual planning 或 image foresight
- 训练或加载 planner
- 可视化 plan prediction
```

### Week 4：low-level action head

```text
- 使用 ground-truth plan 训练 low-level policy
- 检查 action prediction error
- 保存 action trace
```

### Week 5：闭环 rollout

```text
- 写 evaluation / rollout script
- 接 env.step 和 env.render
- 保存 mp4
- 收集 success / failure logs
```

### Week 6：分析和扩展设计

```text
- 统计成功率
- 做 failure taxonomy
- 选定后续论文方向：failure recovery / last-mile / efficient VLA-H
```

---

## 10. 最终检查清单

## 10.1 复现基础检查

```text
[ ] 仓库能正常 import
[ ] 依赖安装完成
[ ] 数据集路径正确
[ ] checkpoint 路径正确
[ ] dataloader 能输出 batch
[ ] batch schema 已记录
[ ] action normalization 已理解
```

## 10.2 模型检查

```text
[ ] ActionOnly / Integrated forward 能跑
[ ] high-level planner 能输出 plan
[ ] low-level action head 能输出 action chunk
[ ] checkpoint 能保存和加载
[ ] small overfit 成功
```

## 10.3 可视化检查

```text
[ ] dataset sample 可视化
[ ] plan prediction 可视化
[ ] action trace 可视化
[ ] rollout video 保存成功
[ ] failure case 保存成功
```

## 10.4 实验检查

```text
[ ] 至少一个任务可闭环 rollout
[ ] 至少保存成功和失败样例
[ ] 统计 success rate
[ ] 统计 action error
[ ] 统计 planner error
[ ] 完成 failure taxonomy
```

## 10.5 后续扩展检查

```text
[ ] 明确 VLN 接口
[ ] 明确 last-mile pose selection 接口
[ ] 明确 monitor / recovery 接口
[ ] 确定后续论文方向
```

---

## 11. 最重要的结论

这项复现工作的核心不是“复现所有 VLA-OS 论文数字”，而是建立一个可运行的 VLA-H manipulation pipeline：

```text
数据 → planner → low-level action head → simulator rollout → 视频与日志
```

完成之后，你将获得：

```text
1. 一个可复用的 VLA-H baseline
2. 一个能生成仿真视频的 manipulation backend
3. 一套 plan/action/failure 日志系统
4. 一个能继续接入 VLN 和 last-mile navigation 的接口
5. 一个后续做 failure-aware VLA-H 或 manipulation-aware VLN 的实验平台
```

第一阶段不要求高成功率。真正关键的是：

```text
系统能跑通，过程能看见，失败能分析，模块能扩展。
```
