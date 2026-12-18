# 贡献指南 (Contributing)

欢迎提交 Issue、Bug 报告、中文方言/历史语料训练参数优化或 Pull Request！

## 开发环境准备

1. 创建轻量客户端与测试虚拟环境（无需 GPU 即可跑全套单元测试）：

```bash
python -m venv .venv
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
pip install -r requirements_client.txt
pip install fastapi uvicorn python-multipart pyyaml httpx pytest pypinyin
```

2. 运行单元测试：

```bash
pytest -v
```

> 说明：`tests/test_dataset_slicer.py::test_real_cks_bundle_integrity` 仅在本地生成了 `dataset_prep/out/manifest.json` 后运行，全新克隆仓库时会自动跳过。

## 修改 Colab Notebook 规范

- 请勿手工直接编辑 `colab/CKS_GPT_SoVITS_Colab_AllInOne.ipynb` 的 JSON！
- 所有修改请改在生成器脚本 [`colab/build_colab_notebook.py`](colab/build_colab_notebook.py) 中，然后运行：

```bash
python colab/build_colab_notebook.py
```

再将重新生成的 `.ipynb` 一并提交，保证脚本与 Notebook 严格同步。

## 提交前检查

- 不要提交任何个人路径、临时隧道域名（`*.trycloudflare.com`）、`client/client_settings.json`、音频素材或模型权重文件（`.ckpt` / `.pth` / `.wav` / `.zip`）。
- 不要打包或再分发第三方闭源安装包（例如 VB-Cable 安装程序）。
- 确保所有新增逻辑包含对应的单元测试且 `pytest -v` 全部通过。
