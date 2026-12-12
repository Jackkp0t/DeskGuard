# DeskGuard 团队开发

## 安装与验证

从仓库根目录执行。参考环境为 Windows 和 64 位 Python 3.10。PyTorch 按机器选择 CPU 或 CUDA 安装源。P5 使用 CUDA 12.1 构建，其他安装组合需在对应机器验证。[PyTorch 历史版本安装说明](https://pytorch.org/get-started/previous-versions/#v251)

```powershell
py -3.10 -m venv .venv
$python = ".\.venv\Scripts\python.exe"
& $python -m pip install torch==2.5.1 torchvision==0.20.1 --index-url https://download.pytorch.org/whl/cu121
& $python -m pip install -r requirements-dev.txt
& $python -m pip check
& $python -m pytest -q
```

无 NVIDIA GPU 时将安装源末尾的 `cu121` 改为 `cpu`。各命令中的 `$python` 指向项目虚拟环境。只运行项目时可安装 `requirements.txt`。测试和生成实验图表使用 `requirements-dev.txt`。pytest 可用合成数据执行，无需数据集及权重。

YOLOE 推理还需执行 `& $python -m pip install -r requirements-yoloe.txt`。该清单校验 P5 环境所用 CLIP 源码归档。如果上游分支更新导致哈希不匹配，复现实验时使用团队保存的同哈希归档，或记录并验证新版 tokenizer 后另建实验版本。三份清单固定直接依赖版本，传递依赖以各自环境的安装结果为准。记录正式实验环境时保存 `python -m pip freeze` 和实际导入的版本。

## 权重、数据与实验产物

Git 仓库保存源码、配置、测试和经检查的实验报告。模型权重、原视频、人工标注、数据集压缩包、跟踪缓存及带画面输出放在本地目录，团队共享使用有访问权限的存储。

团队成员从上游下载以下三个文件，直接放到 `models/`。文件名保留原样，使用 `Get-FileHash models/yolo11s.pt,models/yoloe-11s-seg.pt,models/mobileclip_blt.ts -Algorithm SHA256` 与 P5 配置逐项比对。哈希不同会导致正式实验拒绝加载。[版本和 SHA-256](configs/p5.yaml)

- [YOLO11s 人体与固定词汇权重](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo11s.pt)
- [YOLOE-11s 物品权重](https://github.com/ultralytics/assets/releases/download/v8.4.0/yoloe-11s-seg.pt)
- [MobileCLIP 文本编码器](https://github.com/ultralytics/assets/releases/download/v8.4.0/mobileclip_blt.ts)

官方预训练权重已有下载来源，Git 只记录来源和校验值，避免每次克隆都下载大文件。团队自训权重优先放私有制品存储，并记录版本、来源和 SHA-256。若团队确实需要随 Git 版本获取自训权重，再决定是否用 Git LFS，并确认存储配额和分发许可。

复现正式结果时从团队共享区获取对应版本的 `dataset/`，保留相对路径、原始标注和冻结标注。提交前检查暂存列表，论文图表可随代码提交，含人物画面、原始标注或个人信息的产物留在授权共享区。

## 分支与评审

1. 从最新 `main` 建任务分支，每个 PR 集中处理一个任务。
2. PR 说明改动、测试结果和复现命令。涉及实验时记录数据版本、配置和权重哈希。
3. 由另一位组员复核后合并。阶段进度或结论变化时更新开发规格第 0 节和进度文档。已有冻结结果作为版本记录，新实验另建目录。
