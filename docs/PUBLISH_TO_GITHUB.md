# 源码发布检查清单

本仓库只发布代码、笔记本、校对文本和文档。更新版本时，请在仓库根目录完成以下检查。

1. 运行 `python colab/build_colab_notebook.py`。检查笔记本无执行结果、访问口令和临时链接。
2. 按 [贡献指南](../CONTRIBUTING.md) 安装依赖，运行 `python -m pytest -v`。没有本地历史训练集时，真实数据包检查会跳过。
3. 检查 `git status --short`、`git diff --cached --check` 和 `git diff --cached --stat`。确认提交邮箱为预期地址，并核对 `git ls-files` 中的文件。已被 Git 跟踪的文件仍需单独检查。
4. 核对 README 的 Colab、下载与文档链接。推送后从全新目录克隆公开分支，再运行一次离线测试。

请勿发布个人配置、录音、模型、日志、私有隧道链接或第三方驱动。`cks_finetuned_weights.zip` 内含参考原声，`cks_slices_for_colab.zip` 内含可识别说话者的切片。两者均应保留在个人环境中。
