# Pneumonia-Aid：基于深度学习的胸部 X 光肺炎辅助筛查与可解释可视化系统

> **教学免责声明**：本系统基于 Kaggle 公开匿名儿科胸片数据集（Kermany et al., *Cell* 2018，CC BY 4.0）构建，仅用于《人工智能导论（理工）》课程教学演示，**不构成任何临床医疗诊断依据**。严禁上传或公开任何真实个人病历及含隐私水印影像。

## 项目简介

本项目为《人工智能导论（理工）》单人课程大作业，核心目标是构建一个前后端连通、实验规范、可复现的医学影像辅助筛查应用：

- **数据防泄漏**：先按原始字节 `sha1` 全局去重，再按带命名空间的病人编号 `patient_key` 执行 `StratifiedGroupKFold` 分组划分（`Train / Val / Test` 约 71.4% / 14.3% / 14.3%），并冻结 `splits_v1.csv` 的 SHA1。
- **公平对比实验**：在统一数据划分、预处理、优化与早停规范下，对比 4 组模型（自建基线 CNN、增强+类权重 CNN、ResNet18 微调、MobileNetV2 微调）× 3 个随机种子。
- **可解释与阈值权衡**：所有判定阈值（高敏感防漏诊 / 平衡 / 高特异）仅在验证集（Val）上确定，测试集（Test）封存至实验冻结后仅评估一次；自实现 Grad-CAM 热力图辅助分析病灶关注与捷径学习风险。
- **交互式演示**：基于 Streamlit 构建单图筛查、阈值实时调节、Grad-CAM 叠加与实验对比看板。

## 环境搭建（Windows 11 + PowerShell 7 + RTX 5070 CUDA 12.8）

```powershell
# 1. 设置 E 盘缓存与凭据目录（一次性，重开 pwsh 生效）
[Environment]::SetEnvironmentVariable("TORCH_HOME", "E:\cache\torch", "User")
[Environment]::SetEnvironmentVariable("KAGGLE_CONFIG_DIR", "E:\secrets\kaggle", "User")

# 2. 激活项目专属环境
conda activate E:\conda\envs\pneumonia_proj

# 3. 准备本机路径配置
Copy-Item configs\paths.example.yaml configs\paths.yaml
# 按本机实际位置编辑 configs\paths.yaml 中的 data_root

# 4. 可编辑安装本项目包并执行环境自检
python -m pip install -e .
python scripts/check_env.py
```

## 快速运行（MVP 端到端闭环）

```powershell
conda activate E:\conda\envs\pneumonia_proj
Set-Location E:\dev\pneumonia-aid

# 1. 生成 256x256 内存缓存（一次性，约 28 秒）
python -m pneumo.data.cache --config configs/data.yaml

# 2. 训练 Exp-1 基线（RTX 5070 约 3.7 分钟）并汇总 Val 指标
python -m pneumo.training.train --config configs/exp1_cnn_baseline.yaml --seed 42
python -m pneumo.evaluation.summarize

# 3. 启动 Streamlit 交互前端
streamlit run src/pneumo/app/streamlit_app.py

# 4. 运行自动化门禁测试
pytest -q -m "not gpu and not data and not slow"   # G0 快速门禁
pytest -q                                          # G4 全量门禁（含 GPU & Data）
```

## 目录导航

- `configs/`：路径模板、数据划分配置与全部对比实验 YAML 配置
- `docs/requirements.md`：需求范围、课程硬门槛与合规声明
- `docs/interfaces.md`：数据、Checkpoint 与前后端推理统一契约（v1.0）
- `docs/design-decisions.md`：关键技术决策与理由留痕
- `docs/PROGRESS_LOG.md`：**项目推进日志**（每次阶段推进同步更新，便于回溯与续接）
- `src/pneumo/`：模块化源码（`data` / `models` / `training` / `evaluation` / `explain` / `inference` / `app`）
- `scripts/`：环境自检、数据校验、EDA、批量实验、一次性 Test 评估与自动出图脚本
- `tests/`：4 个核心 `pytest` 自动化门禁测试套件

## 许可说明

- 本仓库源代码采用 [MIT License](LICENSE)。
- 数据集原始发布来源：Kermany D.S. et al., *Identifying Medical Diagnoses and Treatable Diseases by Image-Based Deep Learning*, *Cell* 172(5):1122–1131, 2018（CC BY 4.0）。
