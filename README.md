# LASR-DSGNet

用于工业表面缺陷分割的模型代码，包含 ALC 自适应局部上下文、CFA 粗特征对齐和 SBS 软边界监督相关组件。

- `models/`：完整模型、三个模块及继承的 DSGNet 组件。
- `utils/boundary.py`：软边界目标构造。
- `requirements.txt`：依赖列表，需 Python 3.10+、PyTorch 2.4+（低于 3.0）。

代码来源和许可状态见 `THIRD_PARTY_NOTICES.md` 与 `LICENSE_STATUS.md`。
