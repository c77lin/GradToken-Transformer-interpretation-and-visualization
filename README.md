# GradToken：最小可复现实现

本目录从 `C:\Previous\Transformer-Explainability2024` 的真实修改代码中提取
并整理了论文 **GradToken: Decoupling tokens with class-aware gradient for
visual explanation of Transformer network** 的核心算法。实现去除了 LRP
（Layer-wise Relevance Propagation，逐层相关性传播）自定义算子和大量消融
实验残留，只保留理解与复现 GradToken 所需的部分。

源码定位：

- 视觉 GradToken hook：
  `baselines/ViT/ViT_explanation_generator.py:60-70`；
- 视觉 GradToken 主算法：
  `baselines/ViT/ViT_explanation_generator.py:383-515`；
- ViT 注意力矩阵保存：
  `baselines/ViT/ViT_new.py:57-128`；
- BERT 实验版本：
  `BERT_explainability/modules/BERT/ExplanationGenerator.py:48-95`；
- 可用的视觉调用示例：
  `baselines/ViT/generate_visualizations_savefig.py:75-76`。

## 1. 代码逻辑概括

baseline 的 ViT 流程是：

1. 将图像切成 patch，并把每个 patch 映射为空间 token；
2. 在 token 序列前加入 class token；
3. 多层 Transformer block 计算多头自注意力；
4. 最后一层只取 class token，经线性分类头产生类别分数；
5. baseline 解释方法保存注意力矩阵，或对注意力矩阵求类别梯度，再进行
   attention rollout（把多层注意力矩阵相乘）得到空间热图。

GradToken 指出，原始 class-token 注意力混合了多个类别的语义，往往只能区分
前景和背景。它不修改或重新训练模型，而是在解释阶段使用目标类别的梯度对
class token 进行语义解耦。

作者代码通过 forward/backward hook 捕获最后一层 `qkv` 线性层的输出和输出
梯度。`qkv` 被重新排列为 `[Q,K,V] × batch × head × token × channel`，
随后执行 `gq.matmul(k.transpose(-2, -1))`。这会同时计算所有 query token
与所有 key token 的相关性；最终只保留第 0 个 query，即 class token。

## 2. 最核心的创新

设最后一个 Transformer block 的 query 和 key 分别为
`Q, K ∈ [batch, head, token, channel]`，目标类别分数为 `y_c`。

```python
# 论文公式 (7)：取目标分数对最后一层 query 中 class token 的梯度
class_query_gradient = query.grad[:, :, 0, :]

# 论文公式 (8)：把该类别梯度作为 1x1 卷积核，与空间 key token 做通道点积
spatial_keys = key[:, :, 1:, :]
class_relevance = torch.einsum(
    "bhd,bhsd->bhs", class_query_gradient, spatial_keys
)
```

这两行张量计算是 GradToken 与 baseline 的本质区别：

- baseline TransAttrib 对注意力矩阵 `A` 求梯度；
- GradToken 对 query `Q` 求梯度；
- 该梯度随目标类别变化，因此成为“类别感知的 class token”；
- 再与 key `K` 的每个空间 token 计算相似度，得到类别相关性。

直接对应作者代码的安全整理版位于
[`author_core.py`](author_core.py)。独立 ViT 实现位于
[`gradtoken.py`](gradtoken.py)。两者都按论文最优消融设置实现：

- 公式 (14)：平均聚合最后一层之前的注意力；
- 公式 (16)：用空间 token 之间的注意力矩阵传播相关性；
- 公式 (18)：各头先 ReLU 去除负相关性，再取平均。

## 3. 文件说明

- `author_core.py`：从作者 baseline 提取的核心计算，可直接包装原模型；
- `gradtoken.py`：不依赖原仓库 hook 的独立实现；
- `model.py`：从 baseline 精简的 ViT，并增加 query、key、attention 捕获；
- `demo.py`：单张图像可视化；
- `tests/test_smoke.py`：使用小型随机 ViT 验证反向传播、形状、数值范围和
  类别选择性；
- `requirements.txt`：最小依赖。

## 4. 环境安装

建议 Python 3.10 或 3.11。

```bash
cd GradToken
python -m venv .venv
# Linux/macOS:
source .venv/bin/activate
# Windows PowerShell:
# .venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

若需要 GPU，请根据本机 CUDA 版本先从 PyTorch 官网安装匹配的 `torch` 和
`torchvision`。

## 5. 运行测试

测试不下载模型权重，也不需要 GPU：

```bash
cd GradToken
python -m pytest -q
```

## 6. 生成可视化

第一次运行会下载公开的 ViT-B/16 ImageNet 预训练权重：

```bash
cd GradToken
python demo.py --image path/to/image.jpg --class-index 243 \
  --output outputs/gradtoken.png
```

省略 `--class-index` 时解释模型 top-1 类别。`--class-index` 使用 ImageNet
的 0-based 类别编号。仅验证程序能否运行、且不想下载权重时，可以加
`--random-weights`；随机权重的热图没有语义解释价值。

## 7. Python API

```python
import torch
from gradtoken import GradToken
from model import vit_base_patch16_224

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model = vit_base_patch16_224(pretrained=True).to(device).eval()
images = torch.randn(1, 3, 224, 224, device=device)  # 应替换为正确预处理的图像
maps = GradToken(model).explain(images, targets=243)  # [1, 14, 14]
```

预训练模型要求图像先 resize 到 256、center crop 到 224，再使用
`mean=(0.5, 0.5, 0.5)`、`std=(0.5, 0.5, 0.5)` 归一化。`demo.py` 已实现
这一预处理。

## 8. 与论文完整实验复现的边界

本目录可以复现论文的核心解释算法和单图结果生成流程。若要严格复现论文表格，
还需要：

1. ImageNet-Segmentation、PASCAL VOC 和 ImageNet validation 数据；
2. 按论文设置实现像素准确率（PAcc）、平均精度均值（mAP）、平均交并比
   （mIoU）与正/负扰动 AUC；
3. 使用论文相同的样本划分、类别标签和阈值协议；
4. 对 NLP 实验使用对应的 BERT 分类模型与 ERASER rationale 数据。

这些数据和完整实验协议不属于“核心 GradToken 代码”，因此未复制进最小目录。
baseline 仓库中的 `baselines/ViT/imagenet_seg_eval.py`、
`generate_visualizations.py` 和 `pertubation_eval_from_hdf5.py` 可作为视觉评测
脚手架，将其中的解释器替换为 `GradToken.explain` 即可。

原代码中有两个调用使用了不存在的关键字 `roll=`：

- `generate_visualizations.py:91`；
- `imagenet_seg_eval.py:243`。

`grad_token` 实际参数名是 `flag_roll`。复现时应改为
`flag_roll=True/False`；`generate_visualizations_savefig.py` 和
`imagenet_seg_eval_thresholds.py` 使用的是正确参数名。

## 9. 公式实现细节

论文公式 (14) 写成注意力平均，而作者代码实际把选定层的 head 均值直接求和，
没有再除以层数。由于最后还进行逐图 min-max 归一化，这个正的常数因子不会
改变最终热图。`author_core.py` 忠实保留求和行为；`gradtoken.py` 按论文公式
保留除法。若研究未归一化相关性的绝对数值，必须明确区分这两个约定。

## 10. 原始代码中的可复现性注意事项

作者视觉实现硬编码了以下假设：

- 最后一层固定为 `blocks[11]`；
- head 数固定为 12；
- token 数固定为 197；
- patch 网格固定为 14×14；
- 输入和中间张量固定调用 `.cuda()`。

`author_core.py` 保持算法不变，但将这些值改为从模型和输入动态推断，并支持
CPU。原 BERT `Generator.__init__` 中负责填充 `intermediate_act` 和
`intermediate_vars` 的 hook 当前被注释，因此该文件中的 BERT `grad_token`
不能直接运行；需要先恢复第 25-40 行的 hook。视觉实现的 hook 是启用的。

## 11. 来源与引用

- Baseline: Hila Chefer, Shir Gur, Lior Wolf, *Transformer
  Interpretability Beyond Attention Visualization*, CVPR 2021.
- GradToken: Lin Cheng, Yanjie Liang, Yang Lu, Yiu-ming Cheung,
  *GradToken: Decoupling tokens with class-aware gradient for visual
  explanation of Transformer network*, Neural Networks 181 (2025), 106837.

使用本实现时，请同时引用 GradToken 论文和 baseline 论文，并遵守原
`Transformer-Explainability` 仓库的 MIT License。
