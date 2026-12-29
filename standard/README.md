# EggPlant Studio 标准版

标准版面向只想使用软件的用户，不需要安装 Python、使用终端或阅读开发文档。

## 安装

1. 下载同目录下的 `EggPlant-Studio-Standard-Setup.exe`。
2. 双击安装包并按提示完成安装。
3. 从开始菜单启动 EggPlant。

也可以从 GitHub Release 下载：

https://github.com/thanksuny/EggPlant-Studio/releases/tag/v0.1.0

## 使用

- 首次训练时，软件自动下载所需运行组件，需要网络连接。
- 添加语料后点击“开始”，其余训练步骤自动完成。
- 设置页可调整训练资源占用；软件会识别 CPU、可用 CUDA GPU、内存和显存，并自动选择批次与线程。
- 任务页显示运行状态，进度自动保存。
- 关闭窗口不会中断后台任务，关机或异常退出后可从检查点恢复。

此安装包是已验证的 `v0.1.0` 标准版基线。仓库中的本地实验功能会在后续版本构建验证后更新到安装包。
