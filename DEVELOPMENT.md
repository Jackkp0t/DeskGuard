# DeskGuard｜桌面物品遗留检测开发规格

> **课程题目：**《基于开放词汇检测与时空关联的桌面物品遗留检测研究》  
> **用途：** 项目根目录开发文档，供 Codex、Claude Code、Cursor 等编码 Agent 阅读并逐阶段实现。  
> **版本：** v1.1 · 2026-12-12
>
> 每次新会话先按 [AGENTS.md](AGENTS.md) 阅读本文和 [README.md](README.md)，再开始操作。第 0 节保留交接摘要，详细内容分见[开发目标](GOALS.md)和[开发进度](PROGRESS.md)。
>
> **约束：** 两人小组、三次实验课工作量、四分钟答辩；优先完成可信实验与可运行视频 Demo，而非完整产品。

---

<a id="progress"></a>

## 0. 开发进度与交接（2026-12-12）

**P5 全图检测和正式事件对照均已完成。** [p5_v1](configs/p5.yaml) 固定检测样本、模型参数、5 秒等待和三种规则的评测设置。S07_1 与 S07_3 内容相同，只计前者。详见[开发进度与验证记录](PROGRESS.md)和[事件报告](experiments/p5_v1_events/README.md)。

- **验证证据**　pytest 和 unittest 各通过 54 项。92 张正式图的[共享类 micro F1](experiments/p5_v1_detection/detection_metrics.csv) 分别为 YOLO11s 0.8485、YOLOE 0.8519。23 段视频共 21080 帧，静止、无人、放置者规则的[事件 F1](experiments/p5_v1_events/event_metrics.csv) 分别为 0、0.2857、0.6400。三段案例视频 2740 帧已读回，单人和双人均有默认 5 秒到期的实拍证据。
- **标注复核**　已按原片和[两组机位](configs/event_cameras.yaml)复核动作帧，[另存修订版](dataset/annotations/p5_v1/README.md)，保留原片和原表。去重后 32 个周期，13 正、19 负。S05_1 相隔 5.017 秒，若返回提前一帧，放置者规则 F1 为 0.6667。
- **限制**　修订时间未经第二位标注者独立复核。笔袋错类、重复轨迹及原有物品换 ID 仍会导致误报和漏报。正式集返回或取走未提醒不等于已验证取消机制。
- **下一步建议**　P6 前先开展 [P5.7 物品检测与跟踪优化](#p57)。任务已列入计划，尚未实施。第一步按[补拍计划](PROGRESS.md#next)扩充调试集，保留 P5 原始结果。事件 F1 ≥ 85% 为开发目标，当前实测仍为 64.00%。

## 1. 项目目标与边界

在固定机位、单桌、最多两名桌边参与者的场景中，关联新放下的物品与放置者。放置者离开、等待期满且物品仍在桌上时，每个放置周期只提醒一次。系统不识别个人身份或推断物品所有权。

[开发目标](GOALS.md)列出典型场景、研究问题、范围和阶段验收条件。下文保留架构、算法、数据契约、实验方案及工作协议。

## 2. 系统架构

```mermaid
flowchart TD
    V[原始视频] --> P[YOLO11 人体检测与 ByteTrack]
    V --> O[YOLO11 或 YOLOE 物品检测]
    O --> R[物品 ROI 与轻量跟踪]
    P --> C[统一帧记录与缓存]
    R --> C
    C --> A[新物品放置与时空关联]
    A --> F[遗留有限状态机]
    F --> E[提醒事件与结果视频]
    C --> B[共享检测结果的基线]
    B --> M[事件实验评估]
    E --> M
```

- **感知层：** 使用预训练模型，统一输出原图坐标和类别名。
- **理解层（自主设计重点）：** 物品跨帧关联、放置事件、放置者匹配、等待与取消机制。
- **实验层：** 独立读取人工标签；对比方法共用冻结的感知结果；输出真实指标。
- **展示层：** 离线 MP4 处理与可视化，优先 CLI，无需开发前端。

## 3. 技术栈与运行环境

| 组件 | 选择 |
|---|---|
| 语言 | Python 3.11（或现有兼容环境） |
| 深度学习 | PyTorch、Ultralytics |
| 人体模型 | YOLO11n/s（先用轻量权重验证） |
| 人体跟踪 | ByteTrack（Ultralytics 内置） |
| 物品模型 | YOLO11 固定词汇基线、YOLOE-11s-seg 文本提示模型 |
| 图像与视频 | OpenCV |
| 数据处理 | NumPy、pandas、PyYAML |
| 匹配算法 | SciPy（需要时使用匈牙利匹配） |
| 测试与图表 | pytest、matplotlib |
| 标注 | Excel/CSV、Labelme JSON |

建议在 Windows 终端创建 Conda 环境（若现有环境已满足则复用）：

```powershell
conda create -n deskguard python=3.11 -y
conda activate deskguard
python -m pip install ultralytics opencv-python numpy pandas scipy pyyaml matplotlib pytest
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

以上为初始依赖，不要求盲目升级。实际选定可运行版本后锁定直接依赖并保存环境信息、模型权重文件名和 SHA-256。GPU 可用则优先使用 CUDA；CPU 允许离线慢速处理，不要求实时。首次使用权重与文本编码器可能需要联网下载。已验证的权重放到 models/，不得将下载失败当成模型测试通过。

参考官方文档：
- YOLO11：https://docs.ultralytics.com/models/yolo11/
- YOLOE：https://docs.ultralytics.com/models/yoloe/
- Track / ByteTrack：https://docs.ultralytics.com/modes/track/
- Labelme：https://github.com/wkentaro/labelme

注意 Ultralytics API 会随版本变化。优先检查已安装版本和官方文档，先运行最小 smoke test，再固定调用方式。

## 4. 项目目录

以下为建议结构，**已有项目时先检查并复用实际目录，不要强制重构或覆盖用户文件**。

```text
DeskGuard/
├── DEVELOPMENT.md              # 本文档
├── README.md                   # 安装、运行、实验复现
├── requirements.txt
├── .gitignore
├── configs/
│   ├── default.yaml            # 模型、阈值、类别、评测配置
│   └── rois.yaml               # 机位与检测区域
├── dataset/
│   ├── dev/                    # 调试集，不参与最终指标
│   ├── test/                   # 正式测试集，可保留现有子目录
│   └── annotations/
│       ├── events.csv
│       └── detection/
│           ├── images/         # 抽帧 jpg 及同名 Labelme json
│           └── manifest.csv    # 图片、源视频、帧号、时间戳、划分
├── models/                     # 权重（本地）
├── scripts/
│   ├── extract_frames.py       # 视频抽帧
│   ├── check_dataset.py        # 文件、标签、时间范围检查
│   ├── smoke_models.py         # 两模型试跑
│   └── select_roi.py           # 手工选取 ROI，可选
├── src/deskguard/
│   ├── types.py                # 数据结构
│   ├── config.py               # 配置及参数验证
│   ├── video_io.py             # 读写视频、时间戳
│   ├── detector.py             # YOLO11 / YOLOE 适配器
│   ├── person_tracker.py       # 人物轨迹
│   ├── object_tracker.py       # 物品轨迹及生命周期
│   ├── roi.py                  # ROI 计算及坐标转换
│   ├── association.py          # 时空评分与拒绝关联
│   ├── event_engine.py         # 状态机
│   ├── baselines.py            # 两种事件基线
│   ├── cache.py                # 感知结果缓存
│   ├── pipeline.py             # 组装流程与事件输出
│   ├── visualizer.py           # 框、状态、提醒字幕
│   ├── evaluator.py            # 指标与匹配
│   └── cli.py                  # 命令入口
├── tests/                      # 单元测试与合成轨迹
├── outputs/                    # 结果视频、轨迹缓存、日志
└── experiments/                # 对照实验 CSV、图表、记录
```

可使用 main.py 作为轻量入口，或 python -m deskguard.cli（需配置可导入包路径）。从第一阶段确定一种调用方式并保持一致。

Git 只提交源码、配置、测试、文档和不含敏感内容的标注/必要小样本。原始视频、带人物画面的抽帧、权重、缓存、输出视频通常应忽略，数据另行私下共享。不得自动清除既有 Git 历史或删除原始素材。示例忽略项：

```gitignore
.venv/
__pycache__/
.pytest_cache/
dataset/dev/
dataset/test/
dataset/annotations/detection/images/
models/
outputs/
*.pt
*.onnx
```

保留 manifest、事件标注等不含敏感内容的必要元数据；提交实验表前检查真实身份信息。禁止因上传失败未经授权重写历史。

## 5. 数据规范

### 5.1 数据划分（按原拍摄计划）

调试约 6 段（D01–D06）；正式约 24 段（8 类 × 3 段）。实际数量以本地清查为准。不要根据测试结果删换样本。

| 场景 | 预期（以真实视频为准） | 核心测试 |
|---|---|---|
| S01 单人遗留 | 提醒新物品 | 基础流程 |
| S02 双人、放置者离开 | 只提醒离开者放下的物品 | 旁观者在场 |
| S03 持续使用 | 不提醒 | 反驳静止超时 |
| S04 携物离开 | 不提醒 | 取走取消 |
| S05 短暂离开并返回 | 不提醒 | 等待窗口取消 |
| S06 桌面原有物品 | 不提醒 | 初始化排除 |
| S07 短暂遮挡后遗留 | 提醒 | 漏检容错 |
| S08 双人交叉干扰 | 只提醒目标物品 | 时空关联优于最近距离的潜力 |

### 5.2 事件标注 events.csv

每个视频中的每件相关物品为一条记录（若同一物品视频中有多个独立放置周期，应增设 episode_id）。时间为视频时间轴上的秒，不使用系统时钟。未知或不适用留空，不用 0 代替。

```csv
video_id,object_id,class_name,placer_id,preexisting,place_time,leave_time,return_time,remove_time,expected_alert_time,should_alert,notes
S02_01,O01,book,,1,,,,,,0,原有书本
S02_01,O02,glasses_case,A,0,8.0,16.0,,,21.0,1,甲离开乙仍在
```

上表**仅为格式示例**。人手松开且物品停稳记 place_time；人物离开活动 ROI 记 leave_time；回到 ROI 记 return_time；物品拿离桌面记 remove_time。应提醒时间为人工事件定义的离开时间 + 预先锁定等待阈值，不能让预测结果决定标签。若在阈值内取走或返回，则负例。视频不足以覆盖等待窗口的事件标为不可判定并单独报告，不硬标负例。

人工 A/B 与追踪数字 ID 不同。object_id 是人工编号，不等于模型 ID。为同类物品记录颜色或位置；建议另建 object_refs.csv，包含 video_id、object_id、reference_frame_id、x1、y1、x2、y2，选可见的桌面稳定帧作为事件匹配依据。可在需要时补充人物放置帧的参考框用于关联准确率评估。

### 5.3 检测标注

约 60–100 个代表帧；若实拍为 24 段，推荐每段抽取约 4 张，并覆盖初始、放置、人员离开、最终状态及遮挡/缺席/远端。抽取策略与标注在正式推理评测前冻结。

- Labelme 矩形 JSON，原图坐标。
- 标注选定类别的所有可见实例（含桌面外同类物品，评估时统一限定全图或桌面 ROI）。
- 完全不可见不画框；部分遮挡以可见区域为统一标准，并在实验说明中记录。
- 无目标图片保留显式空标注，不能把缺少 JSON 当作负样本。
- manifest 记录相对视频路径、唯一 video_id、frame_id（0 起）、timestamp_s、image_path、label_path、split。
- 实际读取/保存成功的帧号写入 manifest；避免两个同名视频覆盖样本。
- 调试和正式视频分开保存；正式集不能反复用于挑参数。

### 5.4 类别映射

内部统一 canonical name，不能直接用不同模型的数字 ID 对比。

| 内部标签 | YOLO11 COCO 常见标签 | YOLOE 提示词 | 备注 |
|---|---|---|---|
| person | person | 不用于物品分支 | 人体跟踪 |
| cup | cup | cup | 必选保底 |
| book | book | book | 原有物品/对照 |
| bottle | bottle | bottle | 实拍有则启用 |
| cell_phone | cell phone | mobile phone | 实拍有则启用 |
| glasses_case | 不支持专门类别 | glasses case | 优先新增类别 |
| id_card | 不支持专门类别 | student ID card | 可选挑战 |
| pencil_case | 不支持专门类别 | pencil case | 备用 |

检测类别、提示词和映射以实际视频为准，调试后锁定。固定词汇模型不支持的专门类别标为 N/A；可以另报告覆盖能力，但不得把不支持直接当作共享类别的零准确率。

<a id="specification"></a>

## 6. 公共数据契约（核心）

使用 dataclass 或简洁类型定义；核心逻辑不要依赖 Ultralytics Results、OpenCV 窗口或模型权重，以便构造离线测试。

```python
@dataclass(frozen=True)
class Detection:
    class_name: str
    bbox: tuple[float, float, float, float]  # xyxy，原图像素
    confidence: float

@dataclass(frozen=True)
class Track:
    track_id: int
    detection: Detection
    observed: bool        # 当前帧实际观测还是推断保留
    last_seen_s: float

@dataclass
class FrameRecord:
    video_id: str
    frame_id: int
    timestamp_s: float
    persons: list[Track]
    objects: list[Track]
```

状态记录还应保存 object_track_id、episode_id、place_ts、placer_track_id（可空）、score、score_margin、leave_ts、状态、确认存在/移除依据等。全局唯一事件键用 video_id + object_track_id + episode_id；不同视频必须重置跟踪器、缓存状态、计时器。

输出提醒示例（非真实结果）：

```json
{
  "video_id": "S02_01",
  "object_track_id": 3,
  "episode_id": 1,
  "class_name": "glasses_case",
  "placer_track_id": 1,
  "place_s": 8.0,
  "leave_s": 16.0,
  "alert_s": 21.1,
  "bbox": [720, 490, 845, 545],
  "association_score": 0.82,
  "method": "ours"
}
```

必须区分 detection confidence（模型）、association score（启发式得分）和 alert（事件判断）。不可将关联得分称为经过校准的概率。

## 7. 模型与核心算法

### 7.1 检测/跟踪接口

- 人体：YOLO11 + ByteTrack，按 person 类过滤，连续帧保持 persist=True；每段视频独立初始化/重置。无跟踪 ID 的检测不得假造轨迹号。
- 物品：YOLO11、YOLOE 各有统一适配器。YOLOE 只需要框，使用文本提示设置类别；不需要实现分割。版本允许时示例：

```python
from ultralytics import YOLOE
model = YOLOE("yoloe-11s-seg.pt")
names = ["cup", "book", "glasses case"]
model.set_classes(names, model.get_text_pe(names))
```

应在初始化时设置提示，而不是每帧重复编码。先验证 API、权重、类别映射再批量推理。人体分支始终处理全图；物品分支可裁剪桌面附近区域，保留适当边界以观察进入过程。

### 7.2 ROI 场景建模

通过固定机位一张参考帧，手工标出桌面多边形与桌边活动区多边形。使用相同机位尺寸的原图坐标，或者归一化顶点（0–1），解析时按帧宽高缩放。不得为每个测试视频随意改变区域；不同机位事先记录各自配置。

- 桌面物品使用中心/底部接触点等统一代理进行 ROI 判断，必要时计算框与桌面交集比例。高杯中心可能高于桌面投影，应通过调试选择合适锚点。
- 人员活动区使用人体框可见的稳定锚点或交叠比例；坐姿或桌子遮挡脚部时不能盲用脚点。绘制 ROI 叠加检查。
- 物品 ROI 裁剪：把 polygon 外接矩形适当扩展，裁剪预测框加上偏移还原原图坐标，所有后处理使用同一坐标系。
- 边界抖动采用连续帧/时间确认，而不是单次穿越立即切换状态。

### 7.3 物品跟踪

固定桌面采用类别一致 + IoU/中心距离匹配，维护物品独立 ID。

1. 每帧将同类观测和现有轨迹构造代价矩阵（1 − IoU 与归一化中心距离加权）。
2. 使用一对一贪心或匈牙利分配，并设距离/IoU 门控。一个检测不能分配给两个轨迹。
3. 匹配成功更新位置、last_seen_s 和稳定计时。
4. 新物品经连续可见且稳定时间后成为放置候选；已有未匹配轨迹短期保留，避免遮挡后重复创建 ID。
5. 人物遮挡、物品漏检与真实取走须区分。持续看不见只能进入 missing/unknown；在可观察且连续无物品或检测到离开桌面时，才确认移除。
6. 允许重新放置开启新 episode；同一 episode 不重复报警。

MVP 可不处理长时间重识别和复杂交接，但需明确报告局限性。跟踪缓冲与采样帧率必须协调。

### 7.4 时空关联（自主方法）

任务：从物品放置前后的短窗口中选最可能的放置者，而不是按最终位置谁最近。

设物品放置时刻 t0，回看 Δ 秒，候选人为该窗口曾在桌边活动且可观察的人。对于候选 i：

- S_space：窗口内人物锚点（或框与物品边界）的最小距离经归一化；空间近得分高。
- S_time：最近进入放置区域或明显接近物品的位置变化时间 t_i 与 t0 的接近程度；若无相关活动，贡献低。
- S_motion：窗口内接近物品的距离减少量，归一化至 [0,1]；不是简单把所有新进入者判为放置者。

建议可解释实现：

```text
S_space = clip(1 - min_distance / D, 0, 1)
S_time  = clip(1 - abs(t0 - t_i) / delta, 0, 1)
S_motion = clip((distance_start - distance_end) / Dm, 0, 1)
S_total = alpha * S_space + beta * S_time + gamma * S_motion
```

D、Dm 按图像/桌面尺度归一化；初始权重 0.40 / 0.35 / 0.25，和为 1。缺失某条线索必须明确处理（保守记低分并记录缺失），无需强行搭造证据。综合最高得分不足或前两名差距小则输出 UNKNOWN。单候选仍需达到最低得分。关联成功后锁定放置者 ID，不随其他人物接近而改变。物品出现不等于放置；初始化漏检后重现、被遮挡后重现须先尝试旧轨迹匹配。

注意：以上是可解释启发式算法，**不是经过训练的模型，不保证识别静坐放置者、交接或完全遮挡场景**。若成功率低，优先用简单单候选/明确歧义拒绝规则做可交付 MVP，再开展权重探索。禁止将人工真实放置者或测试标签传入运行算法。

### 7.5 遗留有限状态机

```mermaid
stateDiagram-v2
    [*] --> PREEXISTING: 初始已有
    [*] --> NEW: 新物品
    NEW --> ATTENDED: 稳定放置且关联成功
    NEW --> UNKNOWN: 关联证据不足
    ATTENDED --> PENDING: 放置者离开确认
    PENDING --> ATTENDED: 放置者返回
    PENDING --> ALERT: 等待到期且物品可见
    ATTENDED --> REMOVED: 确认取走
    PENDING --> REMOVED: 确认取走
    ALERT --> REMOVED: 确认取走
    PREEXISTING --> REMOVED: 确认取走
    UNKNOWN --> REMOVED: 确认取走
```

实现规则：

- 初始约 3 秒内收集桌面已存在的物品，稳定后标 PREEXISTING，不参与新放置提醒。
- ATTENDED：放置者仍在活动区。
- PENDING：放置者连续离开达到确认时间，记录首次离开时刻；等待阈值从该时刻计算（不可重复计算确认时间）。
- 明确离开优先依据可见轨迹越过 ROI；短时漏检不能确认离开。直接消失可借助最后位置/趋势和明确退出区域保守判断，无法区分遮挡时保留未知；不得直接当离开。
- 等待到期且目标确认仍留在桌面，发 ALERT 一次；若当前目标不可见，暂缓而不是根据过期框直接报警。
- 在等待窗口内确认返回取消；若取走发生在同一帧，优先处理移除。任意状态的长时间不可观测单独标 missing/unknown，避免冒充 REMOVED。
- ALERT 是已发生事件，不因随后返回删除历史提醒；可清除屏幕提示。
- PREEXISTING/UNKNOWN 不强制报警；UNKNOWN 对应真实正事件时记漏报/拒判，不从指标中删除。
- 所有计时以视频时间为准，CFR 可用 frame/fps，VFR 优先有效 PTS。记录实际处理时间戳；无效 fps 或时间戳必须明确报错/回退。跳帧时仍按视频时间而非循环次数计时。

### 7.6 初始配置（仅调试用）

```yaml
model:
  person_weights: models/yolo11s.pt
  object_weights: models/yoloe-11s-seg.pt
  device: auto
  imgsz: 640
  confidence: 0.25
  prompts: [cup, book, "glasses case"]
video:
  sample_stride: 1
  initial_window_s: 3.0
  stable_placement_s: 0.5
  object_missing_grace_s: 2.0
  leave_confirm_s: 1.0
  alert_wait_s: 5.0
association:
  lookback_s: 3.0
  weights: {space: 0.40, time: 0.35, motion: 0.25}
  min_score: 0.50
  min_margin: 0.10
evaluation:
  detection_iou: 0.50
  event_time_tolerance_s: 2.0
  # 事件允许延迟上限需在调试集确定并记录
```

实现时校验阈值范围、ROI 顶点、类名、权重存在性和路径。上述参数在 dev 集调试后冻结；等待阈值变化必须重新按独立事件定义生成 Ground Truth，不调整正式测试结果。

## 8. 实现与实验

### 8.1 统一感知缓存

同一视频只推理/跟踪一次，缓存 FrameRecord（JSONL、或明确版本化格式）及元数据：源视频标识、模型版本/权重哈希、提示词、推理配置、ROI、采样策略、FPS。配置或源内容变化时使缓存失效。缓存不读人工标签。事件三种方法共享此缓存和物品候选生命周期（初始化标记、稳定条件和缺失处理统一；记录是否对基线排除原有物品）。保持唯一变量是提醒规则，另可报告原始静止超时不排除原物的敏感性结果，但不混为同一个主实验。

### 8.2 检测实验

| 编号 | 方法 | 目的 |
|---|---|---|
| D1 | YOLO11 全图 | 固定词汇基线 |
| D2 | YOLOE 全图 | 共享类性能与新增类可检出能力 |
| D3 | YOLOE 桌面 ROI 裁剪（增强项） | 小目标识别及推理成本 |

所有方法使用相同冻结图片。D3 若只检测桌面，则主比较统一限定桌面区域：按预定义 ROI 条件过滤真实框和预测框；另报告全图可用结果，不直接混用指标。裁剪框映射回原图。共享类与新增类分表报告。按类别、置信度降序、IoU≥0.5 做预测和真实框一对一匹配。未匹配预测为 FP，未匹配真实为 FN。计算 Precision、Recall、F1、每类样本数和平均推理耗时；可选 mAP，但务必使用合理实现，固定置信度下 F1 不等同 mAP。没有样本/无定义的比率标记 N/A 并说明。

### 8.3 遗留事件实验（主实验）

| 方法 | 规则 |
|---|---|
| Baseline A | 新物品确认稳定并持续停留超过 T 就提醒，不判断人 |
| Baseline B | 新物品稳定存在，桌边所有人离开并持续 T 才提醒 |
| Ours | 新物品与放置者关联，该放置者离开 T 后仍存在才提醒 |

T 统一使用预先冻结的等待时间。共用感知结果、候选物品及丢失/移除处理，不以测试结果单独优化各方法。事件按照具体物品及放置周期匹配，而非只判断视频是否有提醒。

匹配策略：优先使用人工 reference_frame 与模型轨迹同帧同类的 IoU 作一对一映射；预测 ID 不能直接等于人工 ID。对无法自动匹配的少量轨迹使用事先定义的可复核人工匹配记录（不能随方法改变映射）。正确事件至少满足同一物品/周期且在规定允许时间窗内。同物品提前报警、重复报警或错误物品报警计 FP，未正确匹配真实事件计 FN；保留晚报及延迟明细。建议时间窗 [expected_alert_time − 容差, expected_alert_time + 上限]，两侧时间容差及上限在 dev 锁定。不要把时间戳错误的报警直接当正确。除事件级指标外，可单列按物品是否报警的二分类 TP/FP/FN/TN，清楚区别两种定义。

正确匹配事件报告平均/中位数提醒延迟（alert_s − leave_s），可补充超出等待时长的延迟及正确匹配数；不得用漏报的虚构时间计算平均值。

### 8.4 消融（加分项）

| 方法 | 关联机制 |
|---|---|
| A1 | 仅空间 |
| A2 | 空间 + 时间（权重重新归一化） |
| A3 | 空间 + 时间 + 运动 |

共用缓存、候选集和状态机，其他参数不变。记录放置者关联正确数、覆盖率（非 UNKNOWN / 可评估放置事件）、将拒判计错的整体准确率、事件 F1。失败案例按 detector_miss、track_switch、association_ambiguous、roi_error、missing_object 等归因，不编造原因。

### 8.5 结果文件与公式

```text
experiments/<run_id>/
  run_config.yaml
  environment.txt
  detection_metrics.csv
  event_metrics.csv
  matched_events.csv
  association_metrics.csv    # 若做消融
  failures.csv
  figures/
outputs/<run_id>/
  videos/
  alerts.jsonl
  frame_cache/
```

P = TP/(TP+FP)，R = TP/(TP+FN)，F1 = 2PR/(P+R)。明确零分母处理、micro 和 per-class 指标定义、样本规模。给出真实结果和至少一个成功及失败案例；未运行的实验留为“未测”，禁止预填成绩或使用模拟数据冒充真实结果。

## 9. 命令行与可视化交付

建议实现以下命令契约；这些是待实现接口，不代表项目当前已可运行。Agent 可以在说明后调整参数名，但 README 与实现须一致。

```powershell
# 数据检查与抽帧
python scripts/check_dataset.py --config configs/default.yaml
python scripts/extract_frames.py --split test --frames-per-video 4
# 最小模型试跑
python scripts/smoke_models.py --video dataset/dev/D04.mp4 --model yolo11
# 处理单段视频
python main.py run --video dataset/dev/D04.mp4 --config configs/default.yaml --method ours
# 缓存后运行正式对照
python main.py evaluate-detection --config configs/default.yaml --split test
python main.py evaluate-events --config configs/default.yaml --split test --methods static empty ours
```

最终视频需显示：桌面 ROI、活动 ROI、person ID、object ID、类别、放置者 ID、状态及等待倒计时、红框 ALERT 字幕；PREEXISTING、UNKNOWN 用中性颜色。使用模型实际结果，不伪造框。输出视频时长、宽高和采样 FPS 与原始时间轴相符，支持保存而非必须弹窗。中文字体不可用时使用英文字幕；确保 VideoWriter 成功打开并可读回。提醒记录包含事件时间与对应物品，必要时保存截图。

## 10. 分阶段开发计划与验收（Agent 执行路线）

**禁止一次性生成全项目后才测试。每阶段先做最小闭环，运行验收，再继续。**

| 阶段 | 工作 | 最低验收 / 产物 |
|---|---|---|
| P0 数据与环境 | 检查现有仓库、视频元数据、类别、ROI、依赖；检查标注 | 输出清查报告；不修改原视频；缺失标签列清单 |
| P1 模型 smoke | 单段 YOLO11 检测；YOLOE 提示测试；人物跟踪 | dev 输出检测视频，实际检查目标类别与轨迹 ID；记录失败 |
| P2 跟踪与缓存 | 固定 ROI、统一类别/坐标、物品唯一 ID、缓存 | 同一静止物品保持 ID，短遮挡不重复，视频间状态隔离 |
| P3 MVP 状态机 | 单人关联、原有物品排除、离开等待、取消 | 合成测试通过，实拍验证放置至提醒和返回取消。D04、D06 的素材限制见第 0 节 |
| P4 双人关联 | 多候选评分、拒绝关联、旁观者场景 | D05 中放置者离开时可提醒，旁观者不阻止；歧义不会强绑 |
| P5 冻结与实验 | 锁定 dev 参数；正式抽帧标注与三种基线 | 同一正式数据/缓存的真实指标、失败记录、配置可追溯 |
| [P5.7 算法优化](#p57) | 优先改善笔袋检测、重复框和遮挡后的轨迹恢复 | 新旧版本配对对照、回归测试、失败案例及独立验证情况 |
| P6 交付 | README、视频、实验表与 PPT 素材 | 新环境按说明可运行；4 页展示与失败案例齐备 |

建议两人分工：A 负责数据、标注、模型测试、检测实验；B 负责跟踪、时空关联和事件规则；共同完成评测与答辩。时间不足时跳过消融和 UI，不牺牲主实验可信度。

<a id="p57"></a>

### 10.1 P5.7 物品检测与跟踪优化（待开发）

**依据与目标**　[第一版正式对照](experiments/p5_v1_events/README.md)中，放置者规则命中 8 次、误报 4 次、漏报 5 次，事件 F1 为 64.00%。笔袋漏检或错分为书本涉及 2 次误报和 4 次漏报，占全部漏报的 80%。同一水杯重复建轨产生 1 次误报和 1 次漏报，原有杯子换 ID 后又产生 1 次误报。双人场景 6 个正例全部命中。保留现有时空关联、状态机、5 秒等待和事件计分规则，优先改进感知层。**事件 F1 ≥ 85% 为探索目标**，验收时如实报告实测值及退化案例。

下表优先级 P0 表示优先完成，P1 表示增强项，与项目阶段编号分开。每项先写测试，再在调试集上验证。

| 任务 | 优先级 | 工作内容 | 验收依据 |
|---|---|---|---|
| P5.7.1 扩充调试集 | P0 | 补拍笔袋与书本共存、相邻同类物品、原有物品遮挡重现、真实取走再放置。按视频划分调试和独立验证素材 | 保存样本清单、类别分布、独立标签与划分记录，检查重复内容和跨集泄漏 |
| P5.7.2 提示词与分辨率 | P0 | 以 `pencil case` 为基准，比较 `pencil pouch`、`zippered pouch`、`fabric pencil case` 及组合，统一映射为 `pencil_case`。分别试验 imgsz 640、960、1280 | 分别控制提示词和分辨率，报告笔袋召回率、书本误检数、共享类 F1、推理耗时和显存占用 |
| P5.7.3 桌面 ROI 裁剪 | P0 | 按第 8.2 节开展 D3，按机位使用固定裁剪边距，还原原图坐标 | 全图与裁剪使用相同桌面评测区域，核对边界物品、坐标还原、取走证据及耗时 |
| P5.7.4 重复框过滤 | P0 | 在跟踪前先处理同类重复框，再检查跨类别冲突。结合 IoU、中心距离、尺寸、置信度和历史轨迹判断 | 单件物品不重复建轨，相邻两件同类物品仍有独立 ID。统计重复轨迹、误合并和重复提醒 |
| P5.7.5 遮挡恢复与原有物品记忆 | P1 | 对比短期保留 2、3、5 秒。引入休眠轨迹池，结合位置、尺寸与 HSV 颜色直方图恢复轨迹及原有标记 | 遮挡恢复不重复建档或报警，已确认取走后再次放置开启新周期。记录换 ID 和错误恢复次数 |
| P5.7.6 多帧类别融合 | P1 | 为同一物品保留跨帧类别证据，比较置信度加权投票与单帧输出。先检查现有同类匹配门控能否连接错类观测 | 测试书本与笔袋交替误分类、连续漏检及相邻物品。记录类别切换次数、误分类和事件 F1。缺少正确类别证据时不强行改类 |
| P5.7.7 冻结与复测 | P0 | 在调试集选定方案，另存配置、权重哈希、缓存与报告。按相同样本对照第一版、单项改动和最终组合 | 记录 TP、FP、FN、精确率、召回率、F1、延迟与失败明细。每个版本的三种提醒规则共用该版本缓存，核对双人场景及取消行为 |

**实验边界**　保留 `p5_v1` 的标签、配置、缓存及结果。已有 23 段正式视频仅用于冻结后的回归对照，不参与调参。优先使用新增、未参与选参的独立素材验证，缺少独立素材时明确标记未验证。先尝试提示词、分辨率和裁剪。若仍无法检出笔袋，可另评估新增训练样本与模型微调，单列训练成本和结果，避免与开放词汇零样本实验混报。

**理论情景推算**　固定原来的 13 个正例，假设各项修复累积生效且不引入新错误，按 F1 = 2TP / (2TP + FP + FN) 计算。以下后三行均未实测，不作为正式成绩。

| 情景 | TP | FP | FN | 事件 F1 |
|---|---:|---:|---:|---:|
| P5 第一版实测 | 8 | 4 | 5 | 64.00% |
| 假设解决重复轨迹导致的错配 | 9 | 3 | 4 | 72.00% |
| 再消除原有物品换 ID 的误报 | 9 | 2 | 4 | 75.00% |
| 再将两次笔袋错类提醒改为正确命中 | 11 | 0 | 2 | 91.67% |

## 11. 测试清单

核心测试不加载模型；使用手工构造的帧记录、轨迹、时间戳。先写预期断言，再实现算法。

| 测试 | 输入条件 | 预期 |
|---|---|---|
| T01 | 初始已有书本 | 永不产生新放置提醒 |
| T02 | 新水杯、单人放置离开、超过 T | 对该物品报警一次 |
| T03 | 双人，放置者离开，另一人仍在 | 对正确物品报警 |
| T04 | 放置者一直在活动区 | 不报警 |
| T05 | 物品在等待前取走 | 取消 |
| T06 | 人员在等待期内返回 | 取消并重置计时 |
| T07 | 物品短时漏检后恢复 | 维持 ID/周期，不误删 |
| T08 | 人员短时遮挡/检测缺失 | 不自动推断离开 |
| T09 | 同类两件物品 | 独立 ID、独立状态 |
| T10 | 两候选分数过近 | UNKNOWN，不强绑 |
| T11 | 等待到期时物品不可见 | 暂缓报警 |
| T12 | 两段视频连续处理 | 状态、ID、计时独立 |
| T13 | 不同推理速度或合理跳帧 | 同视频时间逻辑一致 |
| T14 | ROI 裁剪框坐标还原 | 返回原图正确位置 |
| T15 | 重复报警、错类、空标注 | 评测正确计数 |
| T16 | 视频末尾不足等待窗口 | 不把不可判定硬算负样本 |

运行 pytest -q；集成测试用 dev 视频；模型不可下载或视频文件缺失时明确标注未运行。不能因 mock 测试通过就宣称实际模型有效。正式实验失败也保留原始日志并分析。

## 12. 四分钟展示与交付

| PPT 页 | 内容 | 建议陈述 |
|---|---|---:|
| 任务 | 场景、痛点、三种方法差异、原创重点 | 35s |
| 数据 | 自建视频、8 类场景、正负分布、标注样例 | 40s |
| 模型 | YOLO11/YOLOE、跟踪、时空关联、状态机 | 65s |
| 实现 | 成功短视频、真实结果表、失败案例、局限 | 55s |

合计约 195 秒（3 分 15 秒），剩余 45 秒用于切换及答辩；根据老师实际计时规则练习。明确现成模型与本人工作边界：现成模型提供检测跟踪，组员自主确定任务、采集标注、设计和理解规则、选择参数、运行实验并解释结果。AI 辅助代码实现、测试、文档时如实说明实际参与程度。

## 13. Vibe coding 工作协议

以下为交给编码 Agent 的持续约束：

1. 每次新会话先按 [AGENTS.md](AGENTS.md) 阅读 DEVELOPMENT.md 和 README.md，再核对现有目录与 Git 状态。**不覆盖已拍摄视频、人工标注和已有未提交修改**。进度或验证结论变化后更新 [PROGRESS.md](PROGRESS.md)，同步更新第 0 节的交接摘要。
2. 优先本地离线处理。不得未经同意上传含人物、校园卡信息的素材或推送代码。权重/依赖可按照本地环境要求下载。
3. 每轮只实现一个可验收阶段或一个紧密相关模块；列出计划、改动文件、执行的命令、测试结果和剩余风险。
4. 使用可读的 Python、明确类型和配置、模块接口与小范围测试；不创建过度复杂的框架，不使用无必要服务。
5. 优先实现最简单但正确的基线。严禁测试集调参、硬编码场景编号以直接触发结果、利用人工标签生成预测、按预期结果伪造检测框或实验日志。
6. 未知参数先用合理默认值标注“暂定”；在 dev 验证后冻结。确实需要用户提供视频/机位信息时才提问；可先完成不依赖实拍的独立模块和测试。
7. 提供实际运行证据；区分已实现、已通过单测、已验证真实视频、尚未验证四类状态。不可用的 GPU/模型/素材属于显式 blocker。
8. 保留可复现命令与 README；发生错误时先定位原因，再修复，不通过屏蔽异常、删测试或改变 Ground Truth 掩盖问题。
9. 只修改用户授权的仓库文件；不执行破坏性 Git 操作，不删除原始数据，不自动提交或推送，除非用户明确授权。
10. 保持课程学习价值：解释核心关联公式、状态转换、IoU 和事件指标；关键逻辑有必要注释，组员能在答辩中独立复述。

### 新会话提示词

> 先按 AGENTS.md 阅读开发文档和 README.md，确认第 0 节进度与本地文件一致，再根据本轮任务继续。保留原始素材、标注和已有修改。仅询问下一步时，说明建议和限制，等待明确的开发指令。

### 后续阶段提示词模板

> 读取 DEVELOPMENT.md 和当前代码/测试，确认上一阶段完成情况。本轮实现 P[阶段编号]，遵循第6–11节的数据契约、算法和验收要求。先提出本轮小范围计划，再实现并运行单元测试与可用 dev 样例。未测实拍时明确说明，不伪造实验结果。保持现有数据、模块和可运行功能不变。更新 README 的运行方法，报告实际验证和未解决问题。

---

**完成定义：** 能处理真实拍摄视频，至少有一个可复核的单人遗留和一个双人遗留案例；具有独立人工标签、相同感知结果的三方法正式对照、可复现配置、失败分析和四页答辩材料。开放词汇实验单独如实报告。不要以功能数量代替证据质量。
