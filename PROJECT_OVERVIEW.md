# VLA-OS 项目结构与使用指南

> 📝 论文：[arXiv:2506.17561](https://arxiv.org/abs/2506.17561) | 🌍 [项目主页](https://nus-lins-lab.github.io/vlaos/) | 🤗 [模型](https://huggingface.co/Linslab/VLA-OS) | 🛢️ [数据集](https://huggingface.co/datasets/Linslab/VLA-OS-Dataset)

---

## 一、项目简介

VLA-OS（Vision-Language-Action OS）是一个用于研究 **规划表示（Planning Representations）** 与 **规划范式（Planning Paradigms）** 的统一框架，专门面向视觉-语言-动作（VLA）模型。

该项目来自 NUS Lins Lab，是论文 *"VLA-OS: Structuring and Dissecting Planning Representations and Paradigms in Vision-Language-Action Models"*（2025）的官方 PyTorch 实现。

### 核心特性

| 特性 | 说明 |
|------|------|
| 🏗️ 高级 VLA 设计 | 多视角历史输入、动作分块（Action Chunking）、独立 Action Head、Block-wise 因果注意力 |
| 🔗 模块化 VLM 主干 | 任意 HuggingFace LLM/VLM 均可接入，论文中使用 Qwen2.5 系列（0.5B/1.5B/3B/7B） |
| 🛠️ 可组合规划头 | 语言规划头、视觉规划头、图像预见规划头，可自由组合 |
| 🔄 三种规划范式 | Action-Only VLA / Integrated VLA / Hierarchical VLA |
| 📈 分布式训练 | VLA 使用 DeepSpeed Accelerator，VLM 预训练使用 FSDP |

---

## 二、目录结构

```
VLA-OS/
├── vlaos/                      # 核心 Python 包
│   ├── datasets/               # 数据集加载与处理
│   │   ├── __init__.py
│   │   ├── cot_utils.py        # Chain-of-Thought 工具函数
│   │   ├── data_utils.py       # 数据处理工具（padding、collation 等）
│   │   ├── datasets.py         # 数据集注册与路由
│   │   ├── materialize.py      # 数据集实例化
│   │   └── rlds/               # RLDS 格式数据集支持
│   │       ├── dataset.py      # RLDS 主数据集类（44KB）
│   │       ├── obs_transforms.py    # 观测空间变换
│   │       ├── traj_transforms.py   # 轨迹变换
│   │       └── oxe/            # Open X-Embodiment 数据支持
│   ├── models/                 # 模型定义
│   │   ├── __init__.py
│   │   ├── projector.py        # 视觉→语言投影器（Linear/MLP/FusedGeLU）
│   │   ├── llm/                # 语言模型主干
│   │   │   ├── base_llm.py     # LLM 基类
│   │   │   ├── qwen25.py       # Qwen2.5 LLM 接入
│   │   │   └── prompting/      # Prompt 构建工具
│   │   ├── vision/             # 视觉编码器主干
│   │   │   ├── base_vision.py  # 视觉编码器基类
│   │   │   ├── dinosiglip_vit.py   # DINOv2 + SigLIP 融合 ViT（主用）
│   │   │   ├── dinov2_vit.py   # 纯 DINOv2 ViT
│   │   │   └── siglip_vit.py   # 纯 SigLIP ViT
│   │   ├── vlm/                # 视觉-语言模型（VLM）
│   │   │   ├── base_vlm.py     # VLM 基类
│   │   │   └── qwen_vlm.py     # QwenVLM 实现（28KB）
│   │   └── vla/                # VLA 核心模型
│   │       ├── action_only.py          # ActionOnlyVLA：无规划头的基础 VLA
│   │       ├── integrated_vla.py       # IntegratedVLA：规划与动作联合预测
│   │       ├── hierarchical_vla.py     # HierarchicalVLA：高层规划+低层执行
│   │       ├── action_head.py          # 标准 Action Head（注意力+FFN）
│   │       ├── low_level_action_head.py    # 低层 Action Head（Hierarchical 专用）
│   │       ├── language_planning_head.py   # 语言规划头（生成子目标文本）
│   │       ├── visual_planning_head.py     # 视觉规划头（预测关键点 token）
│   │       ├── image_foresight_head.py     # 图像预见规划头（生成未来帧，37KB）
│   │       ├── nn_utils.py             # 共用神经网络工具（RoPE、RMSNorm 等）
│   │       └── ode_solver.py           # Flow Matching ODE 求解器
│   ├── overwatch/              # 日志系统（封装 logging.Logger）
│   │   └── overwatch.py
│   └── training/               # 训练策略
│       ├── accelerator.py      # DeepSpeed Accelerator 训练策略（19KB）
│       ├── base_strategy.py    # 训练策略基类
│       ├── fsdp.py             # FSDP 训练策略（用于 VLM 预训练）
│       └── metrics.py          # 训练指标记录（VLAMetrics）
├── utils/                      # 通用工具函数
│   ├── utils.py                # 全局工具（seed、tokenizer 加载等）
│   ├── model_utils.py          # 模型加载工具（load_qwen_vlm 等）
│   ├── batching_utils.py       # Batch 处理工具（12KB）
│   ├── flow_matching_utils.py  # Flow Matching 辅助（时间步采样等）
│   ├── three_d_tokenizer.py    # 3D 点云编码器（43KB，含 FPS 采样）
│   ├── infinity_utils.py       # Infinity VAE 工具（116KB，图像生成）
│   └── flow_matching/          # Flow Matching 路径定义
│       ├── path/               # 概率路径（CondOT 等）
│       ├── solver/             # ODE 求解器
│       ├── loss/               # Flow Matching 损失函数
│       └── utils/              # 辅助工具
├── scripts/                    # 训练入口脚本
│   ├── pretrain.py             # VLM 预训练脚本
│   └── train_vla.py            # VLA 训练主脚本（9.6KB）
├── commands/                   # Shell 启动命令
│   ├── pertrain_vlm.sh         # VLM 预训练启动（单卡/多卡）
│   └── train_vla.sh            # VLA 训练启动（8 GPU torchrun）
├── config/                     # YAML 配置文件
│   ├── train_vlm.yaml          # VLM 预训练配置
│   ├── colosseum/              # The Colosseum 环境配置
│   ├── deformable/             # 可变形物体任务配置
│   ├── dexart/                 # DexArt 灵巧手任务配置
│   ├── furniturebench/         # FurnitureBench 家具装配配置
│   ├── libero/                 # LIBERO 系列配置（5 子任务集）
│   │   ├── libero_10/          # train_action_only_vla.yaml
│   │   ├── libero_90/          │  train_integrated_vla.yaml
│   │   ├── libero_goal/        │  train_hierarchical_vla.yaml
│   │   ├── libero_object/      └─ ...
│   │   └── libero_spatial/
│   └── peract2/                # PerAct2 双臂操作配置
├── Qwen/                       # 本地 Qwen2.5 模型权重（预下载）
│   ├── Qwen2.5-0.5B/
│   ├── Qwen2.5-1.5B/
│   ├── Qwen2.5-3B/
│   └── Qwen2.5-7B/
├── test/
│   └── test_rlds_dataset.py    # RLDS 数据集加载测试
├── imgs/                       # 文档图片（论文 overview 图等）
├── requirements.txt            # Python 依赖列表（218 行）
├── README.md                   # 英文官方 README
└── LICENSE                     # MIT 许可证
```

---

## 三、核心架构解析

### 3.1 模型层级关系

```
QwenVLM（视觉-语言模型）
  ├── VisionBackbone（DINOv2 + SigLIP 双编码器）
  ├── Projector（视觉特征 → LLM 空间投影）
  └── LLMBackbone（Qwen2.5 语言模型）
        ↓ 提供 KV 特征
VLA 模型（三种范式）
  ├── ActionOnlyVLA
  │     └── ActionHead（注意力跨 VLM 特征）
  ├── IntegratedVLA（继承 ActionOnlyVLA）
  │     ├── LanguagePlanningHead（语言子目标预测）
  │     ├── VisualPlanningHead（关键点 token 预测）
  │     └── ImageForesightPlanningHead（未来帧图像生成）
  └── HierarchicalVLA
        ├── 冻结的 VLM（推理出规划结果）
        └── LowLevelActionHead（基于规划结果的低层执行）
```

### 3.2 三种规划范式

| 范式 | 类名 | 特点 | 适用场景 |
|------|------|------|----------|
| **Action-Only** | `ActionOnlyVLA` | 无规划头，直接从 VLM 特征预测动作 | 基线对比 |
| **Integrated** | `IntegratedVLA` | 规划头与动作头联合训练，梯度共通 | 端到端规划+动作 |
| **Hierarchical** | `HierarchicalVLA` | 先训练高层 VLM 出规划，冻结后训低层执行头 | 分阶段训练 |

### 3.3 规划头类型

| 规划头 | 描述 | 实现文件 |
|--------|------|----------|
| **Language Planning Head** | 生成语言子目标（如 "pick up the cup"），跨注意力融合 VLM KV | `language_planning_head.py` |
| **Visual Planning Head** | 预测关键点位置 token（`<loc_0>` ~ `<loc_1023>`） | `visual_planning_head.py` |
| **Image Foresight Planning Head** | 使用 Infinity VAE + 自回归 Transformer 生成未来观测帧 | `image_foresight_head.py` |

### 3.4 动作训练算法

- **行为克隆（BC / L1 Loss）**：直接回归动作，稳定快速
- **Flow Matching**：基于 Conditional Optimal Transport 路径的流匹配，使用 `CondOTProbPath` + ODE 求解器

### 3.5 视觉编码器

默认使用 `dinosiglip-vit-so-224px`：将 DINOv2 与 SigLIP 两个 ViT 的特征拼接，送入 MLP 投影器再输入 LLM。

---

## 四、支持的数据集与环境

| 数据集 | 说明 | 配置目录 |
|--------|------|----------|
| **LIBERO** | 5 个子集（libero_10/90/goal/object/spatial），桌面操作任务 | `config/libero/` |
| **The Colosseum** | 多场景机器人操作基准 | `config/colosseum/` |
| **FurnitureBench** | 家具装配任务（长时域） | `config/furniturebench/` |
| **DexArt** | 灵巧手操作任务 | `config/dexart/` |
| **PerAct2** | 双臂机器人操作 | `config/peract2/` |
| **Deformable** | 真实世界可变形物体操作 | `config/deformable/` |

数据格式采用 **RLDS（Robot Learning Dataset Standard）**，通过 `dlimp` 库加载。

---

## 五、安装方法

> 硬件要求：NVIDIA A100 80G，CUDA 12.6

```bash
# 1. 克隆仓库
git clone git@github.com:HeegerGao/VLA-OS.git
cd VLA-OS

# 2. 创建 Conda 环境
conda create -n vla python=3.10
conda activate vla

# 3. 安装 PyTorch
pip3 install torch torchvision torchaudio

# 4. 安装 LIBERO 仿真环境
git clone https://github.com/Lifelong-Robot-Learning/LIBERO.git
cd LIBERO && pip install -r requirements.txt && pip install -e . && cd ..

# 5. 安装 dlimp（RLDS 数据加载器）
git clone https://github.com/kvablack/dlimp
cd dlimp && pip install -e . && cd ..

# 6. 安装 Flash Attention（加速注意力计算）
pip install flash-attn --no-build-isolation

# 7. 安装其余依赖
pip install -r requirements.txt
```

---

## 六、使用方法

### 6.1 VLM 预训练

**目的**：在 LLaVA-1.5-Instruct 数据集上预训练视觉-语言主干，使其具备视觉理解能力。

```bash
# 准备数据
mkdir dataset
mv YOUR_llava-v1.5-instruct_FOLDER dataset/

# 启动预训练（FSDP 多卡）
bash commands/pertrain_vlm.sh --config=config/train_vlm.yaml
```

**或直接从 HuggingFace 下载预训练好的 VLM 权重**：[Linslab/VLA-OS - Qwen2.5-VLM](https://huggingface.co/Linslab/VLA-OS/tree/main/Qwen2.5-VLM)

**关键配置参数（`config/train_vlm.yaml`）**：

```yaml
model:
  model_id: qwen25-dinosiglip-224px+0_5b   # 可选 0.5B/1.5B/3B/7B
  vision_backbone_id: dinosiglip-vit-so-224px
training:
  stage: finetune
  epochs: 2
  global_batch_size: 32
  learning_rate: 2e-5
  sharding_strategy: full-shard              # FSDP 全切分
```

### 6.2 VLA 训练

**准备工作**：

1. 将 VLM checkpoint 放到：`runs/qwen25-dinosiglip-224px+0_5b+stage-finetune+x42/checkpoints/latest-checkpoint.pt`
2. 下载 Infinity VAE 权重（图像预见规划用）：[infinity_vae_d32reg.pth](https://huggingface.co/Linslab/VLA-OS/blob/main/auxiliary/infinity_vae_d32reg.pth)
3. 从 [HuggingFace](https://huggingface.co/datasets/Linslab/VLA-OS-Dataset) 下载训练数据

**启动训练**：

```bash
# 示例：在 LIBERO-10 上训练 Integrated VLA（8 GPU）
bash commands/train_vla.sh --config=config/libero/libero_10/train_integrated_vla.yaml

# Action-Only VLA
bash commands/train_vla.sh --config=config/libero/libero_10/train_action_only_vla.yaml

# Hierarchical VLA（先完成 Integrated VLA 训练再运行）
bash commands/train_vla.sh --config=config/libero/libero_10/train_hierarchical_vla.yaml
```

**关键配置参数（以 `config/libero/libero_10/train_integrated_vla.yaml` 为例）**：

```yaml
vla:
  paradigm: integrated             # action-only / integrated / hierarchical
  planning_heads:                  # 可任意组合
    - language_planning
    - visual_planning
    - image_foresight_planning
  planning_mode: implicit          # implicit（无梯度隔离）/ explicit

data:
  data_mix: libero_10
  future_action_window_size: 7     # 动作 chunk 长度
  image_window_size: 2             # 历史图像帧数
  use_wrist_image: true            # 是否使用腕部相机
  use_proprio: true                # 是否使用本体感知

training:
  training_algo: bc                # bc（L1）/ flow_matching
  epochs: 50
  max_steps: 150_000
  global_batch_size: 48
  learning_rate: 1e-4
```

**Shell 脚本说明（`commands/train_vla.sh`）**：

```bash
export PYTHONPATH=.:$PYTHONPATH
export CUDA_VISIBLE_DEVICES=0,1,2,3,4,5,6,7
torchrun --nnodes=1 --nproc_per_node=8 scripts/train_vla.py "$@"
```

### 6.3 在自定义数据集上训练

请参考：[VLA-OS-Language-Planning-Labeling](https://github.com/Panda-Shawn/VLA-OS-Language-Planning-Labeling)

该仓库提供：
- 将自定义机器人数据转换为 RLDS 格式的脚本
- 为自定义数据集生成语言规划标注的工具

---

## 七、关键模块说明

### `utils/three_d_tokenizer.py`（43KB）
实现点云的 3D 编码器，支持：
- FPS（最远点采样）子采样
- 多历史帧拼接
- 与 action head 对齐的嵌入维度（96）

### `utils/infinity_utils.py`（116KB）
Infinity VAE 相关工具，用于图像预见规划头（`ImageForesightPlanningHead`）：
- VAE 编码/解码
- BSC（Binary Scale Coding）噪声注入
- 多尺度自回归图像生成

### `vlaos/training/accelerator.py`
DeepSpeed ZeRO-2 训练策略，特性：
- 支持 bfloat16 混合精度
- AdamW 优化器 + Cosine Warmup 调度
- 分布式 checkpoint 保存与加载

### `vlaos/datasets/rlds/dataset.py`（44KB）
RLDS 格式数据集实现，支持：
- 多相机视角（frontal + wrist）
- 历史帧窗口采样
- 在线图像增强（随机裁剪、颜色抖动）
- 目标图像（goal image）支持

---

## 八、主要依赖

| 库 | 版本 | 用途 |
|----|------|------|
| PyTorch | 2.6.0 | 深度学习框架 |
| Transformers | 4.47.1 | LLM/VLM 加载 |
| DeepSpeed | 0.16.7 | 分布式训练优化 |
| Accelerate | 1.4.0 | 训练加速封装 |
| Flash Attention | 2.7.4 | 高效注意力计算 |
| TensorFlow / TF-Datasets | 2.15.0 | RLDS 数据格式支持 |
| timm | 1.0.15 | ViT 模型组件 |
| einops | 0.8.1 | 张量重排操作 |
| torchdiffeq | 0.2.5 | ODE 求解（Flow Matching） |
| open3d | 0.19.0 | 3D 点云处理 |
| wandb | 0.13.1 | 实验追踪 |
| MuJoCo | 3.3.1 | 仿真环境 |

---

## 九、引用

```bibtex
@article{gao2025vlaos,
  title   = {VLA-OS: Structuring and Dissecting Planning Representations and Paradigms in Vision-Language-Action Models},
  author  = {Gao, Chongkai and Liu, Zixuan and Chi, Zhenghao and Huang, Junshan and Fei, Xin and Hou, Yiwen and Zhang, Yuxuan and Lin, Yudi and Fang, Zhirui and Jiang, Zeyu and Shao, Lin},
  journal = {arXiv preprint arXiv:2506.17561},
  year    = {2025},
  url     = {https://arxiv.org/abs/2506.17561}
}
```

---

## 十、许可证

本项目代码、模型权重及数据均采用 [MIT License](./LICENSE) 授权。
