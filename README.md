# DeskGuard

[开发目标与验收条件](GOALS.md) · [开发进度与验证记录](PROGRESS.md) · [技术规格与交接摘要](DEVELOPMENT.md#progress)

新会话请先按 [AGENTS.md](AGENTS.md) 阅读文档。

DeskGuard 使用固定机位视频研究桌面物品遗留检测。已完成[正式检测对比](experiments/p5_v1_detection/detection_metrics.csv)和[三种提醒规则的正式事件对照](experiments/p5_v1_events/README.md)。放置者规则在 13 个应提醒事件中命中 8 个，误报 4 次，F1 为 64.00%。

## P1 模型试跑

团队成员首次克隆后，按协作指南创建本地环境、安装依赖、获取权重并运行测试。下文涉及 `pytorch_image_view` 和 `models/_p1_deps` 的命令适用于原实验机。新环境直接在已激活的环境中执行对应 Python 脚本。[团队开发与安装说明](CONTRIBUTING.md)

1. 在可运行的 PyTorch 环境中安装 `ultralytics`、`opencv-python` 和 `lap>=0.5.12`。本次使用 Python 3.10、PyTorch 2.5.1+cu121、Ultralytics 8.4.215、OpenCV 5.1.0 和 lap 0.5.14。
2. 将 `yolo11s.pt`、`yoloe-11s-seg.pt` 和 `mobileclip_blt.ts` 放到 `models/`，并为 YOLOE 安装 Ultralytics 的 CLIP tokenizer。可使用官方的 [YOLO11s 权重](https://github.com/ultralytics/assets/releases/download/v8.4.0/yolo11s.pt)、[YOLOE-11s 权重](https://github.com/ultralytics/assets/releases/download/v8.4.0/yoloe-11s-seg.pt)、[MobileCLIP 编码器](https://github.com/ultralytics/assets/releases/download/v8.4.0/mobileclip_blt.ts) 和 [CLIP 软件包](https://github.com/ultralytics/CLIP)。本次把额外依赖放在 `models/_p1_deps`，复用同一台机器的环境时，在 PowerShell 中先执行 `$env:PYTHONPATH = (Resolve-Path 'models/_p1_deps').Path`。
3. 从仓库根目录运行以下命令。脚本默认使用可用的 CUDA 设备，也可传 `--device cpu`。

```powershell
python scripts/smoke_models.py --video dataset/dev/D01.mp4 --model yolo11
python scripts/smoke_models.py --video dataset/dev/D01.mp4 --model yoloe
python scripts/smoke_models.py --video dataset/dev/D05.mp4 --model bytetrack
```

如复用本机的 `pytorch_image_view` 环境，运行 ByteTrack 前在同一个 PowerShell 窗口设置 `$env:MKL_THREADING_LAYER = 'SEQUENTIAL'`。这个环境里的 NumPy MKL 和 PyTorch 各带了一份 Intel OpenMP 运行库，ByteTrack 的矩阵求解需要让 MKL 使用顺序线程层。

`outputs/p1/` 中每项试跑对应一个带框 MP4、一个逐帧预测 JSONL 和一个汇总 JSON。汇总保存阈值、检出帧数、跟踪 ID 统计和权重哈希。逐帧日志记录原图坐标、视频时间戳、置信度和可用的跟踪 ID。

## P2 区域标定、物品跟踪与感知缓存

使用 [区域配置](configs/rois.yaml) 中的原图像素坐标。`desk_wide` 对应 D05 的广角画面，`desk_close` 对应 D01 的桌面近景。新机位从参考帧重新标出桌面、活动区和反光区，并通过 `--camera` 指定。`--crop-objects` 可将物品分支限制到带边距的桌面裁剪区，缓存和视频仍使用原图坐标。

此阶段还需要 PyYAML。复用本机准备好的 P1 环境时可直接执行下面的命令。

```powershell
$env:PYTHONPATH = (Resolve-Path 'models/_p1_deps').Path
$env:MKL_THREADING_LAYER = 'SEQUENTIAL'
python scripts/run_perception.py --video dataset/dev/D05.mp4 --camera desk_wide --object-model yolo11
python scripts/run_perception.py --video dataset/dev/D01.mp4 --camera desk_close --object-model yoloe
$env:PYTHONPATH = (Resolve-Path 'src').Path
python -m unittest discover -s tests -v
```

脚本在 `outputs/p2/<视频名>/<缓存键>/` 下生成 `overlay.mp4`、`frames.jsonl` 和 `metadata.json`。源视频内容、权重、区域、推理参数、运行库或实现有变化时会生成新的缓存键，复跑相同配置会校验并复用已有缓存。

缓存中的人物 ID 和物品 ID 分别编号。反光与重复人体框在 ByteTrack 前过滤，并将原检测框和原因写入 `rejected_persons`。通过检查的人物仍可在桌边活动区外被跟踪，`in_activity_roi` 记录当前帧的躯干锚点是否位于活动区。物品短时漏检时最多保留两秒，`observed: false` 和 `last_seen_s` 表明该框来自上次实际观测。P2 只描述感知结果，P3 负责事件推断。

## P3 单人遗留状态机

在仓库根目录、上述 Python 3.10 环境执行。D04 和 D06 共用 `desk_front` 机位。新建感知缓存时加 `--track-off-table`，使移出桌面的物品仍有机会保持同一 ID。默认 P2 命令仍只跟踪桌上物品。此次感知脚本有改动，重跑旧配置会生成新键，旧缓存可直接用于回放。

```powershell
$env:PYTHONPATH = (Resolve-Path 'models/_p1_deps').Path
$env:MKL_THREADING_LAYER = 'SEQUENTIAL'
python scripts/run_perception.py --video dataset/dev/D04.mp4 --camera desk_front --object-model yoloe --track-off-table
python scripts/run_perception.py --video dataset/dev/D06.mp4 --camera desk_front --object-model yoloe --track-off-table
```

将上一步打印的目录传给 `--cache`。以下为本机实测路径。回放只需原视频、缓存中的 `metadata.json` 和 `frames.jsonl`、OpenCV、NumPy 及 PyYAML，无需加载模型。视频移位时可加 `--video 新路径`，内容哈希必须一致。

```powershell
python scripts/run_events.py --cache outputs/p2/D04/d2223edd6819625f
python scripts/run_events.py --cache outputs/p2/D06/0c6d54fe6950a1c5
python scripts/run_events.py --cache outputs/p2/D01/4d2db30de5017549
$env:PYTHONPATH = (Resolve-Path 'src').Path
python -m unittest discover -s tests -v
# 本机 pytest 8.4.2 单独安装在输出目录。环境已安装 pytest 时可跳过下一行。
$env:PYTHONPATH = (Resolve-Path 'outputs/p3/_test_deps').Path
python -m pytest -q
```

输出位于 `outputs/p3/<视频名>/<运行键>/`。相同输入和实现复跑时校验并复用结果。

- `events.mp4` 显示区域、人物与物品 ID、放置者、状态和倒计时。红色 `ALERT` 表示已发生提醒。
- `alerts.jsonl` 每次提醒一行，没有提醒时为空。用视频名、物品轨迹 ID 和放置周期 ID 区分事件。
- `summary.json` 记录配置、感知缓存键、状态转换、片尾结果与触发依据。片尾还在等待时，状态为 `PENDING`，结论为 `undetermined`，不能计作负例。

### 当前判定规则（调试参数）

1. 前 3 秒首次在桌面观测到的物品稳定后标为原有。连续 0.5 秒内中心离起点不超过画面对角线的 1.2% 才算稳定，放置时刻取这段的起点。
2. 回看放置前 3 秒内实际出现在活动区的人员。单候选沿用 P3 空间分，至少 0.50 才锁定 ID。多候选使用下文的 P4 评分。关联成功后只跟踪该放置者的离开和返回。
3. 放置者连续出区 1 秒后开始显示等待，5 秒从首次出区算起。快速走出画面时，需在区外继续向同侧移动至少画宽的 3%，且人体框触及对应边缘的 1% 范围，才允许用后续缺席补足确认时间。仅检测丢失不能证明离开。同一 ID 返回会取消等待，换 ID 后无法可靠识别返回。
4. 同一物品在桌面外连续观测 0.25 秒才确认移除，重新放置开启新周期。仅有历史框时暂缓提醒，丢失超过缓存保留期则标为 `MISSING`。仅在到期且实际观测到物品仍在桌上时提醒一次。旧版桌面缓存缺少桌外轨迹，无法凭消失确认取走。

P3 调试片仅验证到等待阶段。P5 已获取[单人到期提醒](outputs/p5/evidence/S01_1/cd2e4419ca9d2c8d/events.mp4)与[双人到期提醒](outputs/p5/evidence/S08_1/2ea8ce8694388cff/events.mp4)的完整实拍，取消机制仍需单独复核。

## P4 双人关联

回放入口自动按候选人数选择规则。复用 P2 的 D05 广角缓存，显式指定输出目录以便和历史 P3 结果分开。若重新生成缓存，请替换为感知脚本实际打印的路径。

```powershell
conda activate pytorch_image_view
python scripts/run_events.py --cache outputs/p2/D05/5a909f1a62a95253 --output-dir outputs/p4
# 仅用于检查短片中旁观者在场时的提醒，视频标有 DEV REPLAY
python scripts/run_events.py --cache outputs/p2/D05/5a909f1a62a95253 --output-dir outputs/p4 --alert-wait-s 3
```

默认仍等 5 秒。D05 中手机 O4 关联到 P4，P2 留在活动区。默认回放在等待结束前截断，结论为不可判定。单独的 3 秒调试回放在 23.72 秒提醒一次。覆盖参数只作用于本次回放，并参与运行键计算，不能用调试结果替代 5 秒验收。

### 如何复核关联

在 `outputs/p4/D05/<运行键>/summary.json` 查找 `episodes` 中的 `object_track_id`。`candidates` 按得分降序记录候选，`association_reason` 保留初次决策，`reason` 说明当前状态。设 L 为画面对角线，d 为稳定起点的物品中心到人物框的距离。只使用稳定起点及之前 3 秒内活动区里的实际观测。

| 分项 | 暂定计算规则，各项限制在 0 到 1 |
|---|---|
| 空间 space | 1 − 最小 d / (0.25 L) |
| 时间 time | 从窗口起点开始跟踪 d 的最大值。当 d 不超过 0.125 L 且比最大值减少至少 0.025 L 时，记一次接近并重置最大值。得分为 1 − 距最近一次接近的秒数 / 3 |
| 运动 motion | (首次 d − 末次 d) / (0.10 L) |

多候选总分为 `0.40 × space + 0.35 × time + 0.25 × motion`。无明显接近时 time 为空，仅一次观测时 motion 为空，缺失项按零贡献。最高分低于 0.50 或前两名分差 `score_margin` 小于 0.10 时拒判为 `UNKNOWN`。分数是启发式依据，不能解释为概率。两人都静坐时可能缺少足够的接近证据。

## P5.7 跟踪与配对回放

默认配置沿用 P5。以下命令使用 P1 的 Python 环境和权重。单段视频可选用 YOLOE 全图、`zippered pouch`、去重、5 秒外观恢复与多帧类别融合。

```powershell
python scripts/run_perception.py --video dataset/dev/D01.mp4 --camera desk_close --object-model yoloe --pencil-prompt "zippered pouch" --deduplicate-objects --dormant-seconds 5 --class-fusion --track-off-table
```

正式复测时只推理一次，保存跟踪前的检测框。之后两次回放共享原片、候选、人物轨迹和时间戳，分别评估仅去重和完整时序组合。[修复后事件报告](experiments/p57_review_events/README.md)

```powershell
$run = "outputs/p57/" + (Get-Date -Format 'yyyyMMdd_HHmmss')
python scripts/cache_event_set.py --output "$run/raw" --pencil-prompt "zippered pouch" --deduplicate-objects --dormant-seconds 5 --class-fusion --save-candidates
python scripts/replay_candidates.py --manifest "$run/raw/caches.txt" --output "$run/dedup_cache" --deduplicate-objects
python scripts/replay_candidates.py --manifest "$run/raw/caches.txt" --output "$run/fixed_cache" --deduplicate-objects --dormant-seconds 5 --class-fusion
python scripts/evaluate_event_set.py --manifest "$run/dedup_cache/caches.txt" --output "$run/dedup_eval" --pencil-prompt "zippered pouch"
python scripts/evaluate_event_set.py --manifest "$run/fixed_cache/caches.txt" --output "$run/fixed" --pencil-prompt "zippered pouch"
python scripts/report_events.py --run "$run/fixed" --output "$run/report"
```

`run_perception.py` 和 `cache_event_set.py` 可用 `--weights-dir` 指向已经过校验的权重目录。

回放入口从仓库根目录运行，每次传入新输出目录。三个跟踪开关默认关闭，按本次命令重新选择。回放校验视频和两个 JSONL 的 SHA-256、帧数、帧号与时间戳。启用 `--dormant-seconds 3` 或 `--dormant-seconds 5` 时还会解码原片提取 HSV 特征，秒数从上次实际观测起算。启用 `--class-fusion` 后，书本与笔袋按最近 5 次观测投票。每种规则记录各自提醒时的类别。

外观恢复与事件等待共用视频时间轴。放置者已确认离开后，遮挡期间继续跟踪其返回和再次离开。恢复同一物品时保留有效的离开时刻，到期时不可见则等到恢复可见再提醒。放置者返回会取消原倒计时。

## P5 实验复现

[p5_v1 配置](configs/p5.yaml)固定了检测参数、类别、权重与样本哈希、P4 事件参数、5 秒等待和计分窗口。S07_3 与 S07_1 的 SHA-256 相同，只计 S07_1。原件全部保留。感知缓存可复用，评测和报告使用新目录，以下用时间戳隔离复跑。除 P1 环境外，本机使用 PyYAML 6.0.3、NumPy 2.2.5、torchvision 0.20.1+cu121，绘图使用 Matplotlib 3.10.9 和微软雅黑。

### 全图检测

```powershell
conda activate pytorch_image_view
$env:PYTHONPATH = (Resolve-Path 'models/_p1_deps').Path
$env:MKL_THREADING_LAYER = 'SEQUENTIAL'
$run = "outputs/p5/" + (Get-Date -Format 'yyyyMMdd_HHmmss')
python scripts/evaluate_detection.py --split dev --output "$run/dev"
python scripts/evaluate_detection.py --split test --output "$run/test"
python scripts/report_detection.py --run "$run/test" --output "$run/test/figures"
```

脚本离线运行 D1、D2，默认使用可用的 CUDA。按 manifest 顺序依次对每张 JPEG 和 JSON 的 SHA-256 二进制摘要做整体 SHA-256 校验，缺标直接报错。23 个空标注样本参与正式统计。模型预热一次，逐张测量 predict 调用耗时，CUDA 同步计时，排除 JPEG 解码、预热、提示编码及计分。

同图同类按置信度降序选择未占用且交并比最高的标注框。交并比为交集面积除以并集面积，达到 0.50 算 TP，否则为 FP。未匹配标注计 FN。共享类按水杯、书本、手机合并计数后计算 micro 指标，另列笔袋。精确率为 TP/(TP+FP)，召回率为 TP/(TP+FN)，F1 为 2TP/(2TP+FP+FN)，分母为零或模型无该类别时对应值记 N/A。

[正式运行目录](experiments/p5_v1_detection)包含环境、配置和实现哈希、逐图预测与匹配、分类指标、FP/FN 列表及[对比图](experiments/p5_v1_detection/figures/detection.png)。`failures.csv` 中 FP 索引对应预测列表，FN 索引对应 Labelme shapes，均从 0 开始。跨类别重叠明细仅用于分析，计分不变。

### 三种事件规则共用缓存

```powershell
$run = "outputs/p5/" + (Get-Date -Format 'yyyyMMdd_HHmmss')
python scripts/compare_events.py --cache outputs/p2/D01/4d2db30de5017549 outputs/p2/D04/d2223edd6819625f outputs/p2/D05/5a909f1a62a95253 outputs/p2/D06/0c6d54fe6950a1c5 --output "$run/events_dev"
```

以上为本机调试缓存。命令只读取原片校验哈希和 P2 缓存，不读取人工标签。每个视频独立重置，三种方法共用稳定起点、初始化排除、移除、短时漏检保留及到期可见性判断。每次放置每种方法最多提醒一次。

| 方法 | 起算与重置 |
|---|---|
| static | 从稳定起点计时，物品中心相对锚点移动超过稳定半径时重新计时 |
| empty | 从稳定起点和连续无人起点中较晚者开始，活动区内出现人员即重置，含未分配 ID 的有效人体框。连续漏检可能被误判为无人 |
| ours | 只根据已锁定的放置者判断离开和返回，关联拒判不会阻止另外两种方法运行 |

`summary.json` 保存各视频的原缓存元数据、物品周期、配置、实现摘要和提醒次数。`alerts.jsonl` 保存三种方法的提醒，`observations.jsonl` 保存带物品轨迹及周期的实际桌面观测。调试集的提醒次数不能用作正式事件指标。

### 正式事件实验

正式实验使用 [P5 修订版标签](dataset/annotations/p5_v1/README.md)，原始 CSV 留在上一级目录。修订版在正式推理前根据原片选帧，未使用预测结果定标签。详细文件清单和哈希见 [freeze.json](dataset/annotations/p5_v1/freeze.json)。本地数据及模型未纳入 Git，复现需保持文件内容和相对位置。以下命令从仓库根目录执行。

```powershell
conda activate pytorch_image_view
$env:PYTHONPATH = (Resolve-Path 'models/_p1_deps').Path
$env:MKL_THREADING_LAYER = 'SEQUENTIAL'
$run = "outputs/p5/" + (Get-Date -Format 'yyyyMMdd_HHmmss')
python scripts/cache_event_set.py --output outputs/p5/formal_cache
python scripts/evaluate_event_set.py --manifest outputs/p5/formal_cache/caches.txt --output "$run/evaluation"
python scripts/report_events.py --run "$run/evaluation" --output "$run/report"
```

1. 感知脚本只读视频、模型和配置。按 [两组机位](configs/event_cameras.yaml) 处理 S01–S05 和 S06–S08。桌面按空桌首帧标定，活动区左边界取画宽的 10%，右边界随桌面右端调整。旧调试配置保留。全图 YOLO11s 人体和 YOLOE-11s 物品分支每批 8 帧，末批按实际长度推理。ByteTrack 和物品跟踪逐帧更新，每段视频独立重置。保留桌外物品观测。仅输出帧缓存和元数据，无感知叠框视频。重复运行可校验复用，参数或环境变化请另选缓存目录。
2. 评测脚本校验冻结文件和完整样本集合，调用 compare_events 生成三种方法的预测，再检查选帧时间并调用 score_events 独立计分。原预测、实际观测和逐周期状态在 `evaluation/predictions/`。单独回放某段时可把清单中的目录传给 `scripts/run_events.py --cache`。
3. 报告脚本整理实验配置、指标、轨迹映射、失败明细、提醒记录和图表。脚本使用与检测实验相同的绘图依赖。

两个 CSV 以 video_id、object_id、episode_id 连接。缺省周期为 1，多周期须两表都标明。按同视频、同参考帧、同类且 IoU ≥ 0.50 的观测，按 IoU 从高到低一对一匹配人工周期与轨迹周期，三种方法共用映射。未映射正例仍计 FN。人工应提醒时间必须与离开时间加 5 秒一致，匹配窗口暂定前后各 2 秒，含边界。提早、过晚、重复及错误物品提醒计 FP，没有有效命中则另计 FN。未覆盖等待且无取消证据的周期单列不可判定。仅正确匹配计算从人工离开时刻到提醒的平均及中位延迟。

输出包含 event_metrics.csv、matched_events.csv、failures.csv 和 audit.json。后者保存输入与实现哈希、周期映射和未映射参考。`episode_evidence.csv` 列出各周期匹配轨迹的最终状态。未映射时没有可靠的轨迹归因。`sensitivity_earlier_return.csv` 单列返回提前一帧会改变正负的边界情形，主实验标签与预测保持冻结。
