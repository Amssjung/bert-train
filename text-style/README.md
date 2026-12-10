# text-style：中文文本风格分类

每个文件的逐行讲解在 [docs/](docs/README.md)。

把一段中文分成 `ecomm`（电商）、`news`（新闻）、`tech`（科技）、`spoken`（口语）四类。
目录按课程案例 01–06 的思路组织：数据 → 传统基线 → fastText → BERT → 模型压缩 → 前端。

```text
text-style/
├── common/                 公用代码：读数据、打分、风格特征、BERT/BiLSTM 加载与预测
├── 01-data/                清洗、统计、8:1:1 分层切分
├── 02-baseline/            TF-IDF + 风格特征 + LR；交叉验证诊断与疑似错标
├── 03-fasttext/            fastText 基线
├── 04-bert/                MacBERT 微调、实验预设、汇总、测试集评估、与 LR 融合
├── 05-model-compression/   动态量化、BERT → BiLSTM 蒸馏、大小/延迟/F1 对比
└── 06-app/                 predictor + Flask 接口 + React 页面（web/）
```

每个目录都是进去之后直接 `python xxx.py`，和课程案例一样。所有脚本只用 val 做选择，test 只在最后评估时用。

## 安装

```bash
pip install -r requirements.txt
```

GPU 训练请先按 [PyTorch 官网](https://pytorch.org/get-started/locally/) 装对应 CUDA 版本的 torch。

## 数据

把原始数据放到 `01-data/data/`：

- `zh.csv`：两列，文本和标签，有没有表头都可以
- `class.txt`：一行一个标签，顺序就是标签编号

`zh.csv`、`class.txt` 和人工改标文件 `label_fixes.csv` 进仓库；`prepare.py` 生成的切分文件不进仓库，重新运行就能得到。

## 运行顺序

### 第 0 步：数据与诊断（CPU 就能跑）

```bash
cd 01-data && python prepare.py            # 清洗、切分，打印长度分布和超出 128/256/512 的比例
cd ../02-baseline && python linear.py      # 字 n-gram TF-IDF + LR；--style 加 13 个手工风格特征（在 zh.csv 上反而低 1 个点）
python cv_diagnose.py                      # 5 折交叉验证：F1 的波动范围、最常混淆的类别、疑似错标样本
cd ../03-fasttext && python fasttext_baseline.py
```

`cv_diagnose.py` 会写 `02-baseline/models/suspected_label_errors.csv`：模型在没见过某条样本时，给它的标注标签的概率低于 0.1。

### 修标签（可选，但这份数据最值得做）

zh.csv 的新闻、科技、口语三类混了不少来源不对的句子（例如联合国文件的句子标成口语、对话标成科技），这部分错误模型学不会，也是测试集 F1 的上限。

```bash
cd 02-baseline && python cv_diagnose.py --all-splits   # 对全部 7411 条做交叉验证，写 models/label_review.csv（约 400 条）
```

1. 打开 `label_review.csv`，逐条判断：标签对就留空；标错就在 `new_label` 填正确标签；两类都说得通、或者太短判断不了（如“泰勒”“战斗”）填 `drop`
2. 判断时只看文本和类别定义，不要参考 `predicted` 列，否则会把模型的偏见写进标签
3. 另存为 `01-data/data/label_fixes.csv`（Excel 里选“CSV UTF-8”），重新运行 `prepare.py`
4. 改标在切分之后进行：train/val/test 还是原来那些样本，原始测试集另存为 `test_original.csv`

Excel 会把以 `-`、`=`、`+`、`@` 开头的文本当成公式，存成 `#NAME?`；`prepare.py` 报 “match no text” 时先查这种行。

**第二轮（BERT 交叉验证）**：第一轮用的 LR 抓不到 BERT 才看得出的错标。在第一轮改好、`prepare.py` 重跑之后：

```bash
cd 04-bert && python label_review_bert.py   # 5 折 × 3 轮 MacBERT，GPU 上大约是训练 5 个模型的时间
```

它在 train+val+test 上做交叉验证，把 BERT 判断和标注不一致、且没在 `label_fixes*.csv` 里出现过的行，按 `prob_of_label` 从低到高写进 `04-bert/models/label_review_bert.csv`。
同样逐条填 `new_label`，另存为 `01-data/data/label_fixes_round2.csv`，重跑 `prepare.py`（它按文件名顺序读所有 `label_fixes*.csv`）。
从上往下看，看不完的行删掉再保存：出现在复查表里的行下一轮都算看过。

改过之后从第 1 步重新训练。汇报结果时两个分数都写：`python evaluate.py`（改标后的测试集）和 `python evaluate.py --split test_original`（原始测试集）。

### 第 1 步：BERT 实验（GPU）

把 `chinese-macbert-base` 放在 `04-bert/` 下（和以前一样），或者用 `--model-path hfl/chinese-macbert-base` 直接从 Hugging Face 下载。

```bash
cd 04-bert
python experiments.py base sched len256 fgm ls --seeds 42 43 44   # 每个预设 3 个种子
python summarize.py                                               # 按验证集均值选最好的，写 models/best_run.txt
python evaluate.py                                                # 测试集：F1、95% 置信区间、错例 test_errors.csv
python ensemble.py                                                # 最好那组的几个种子取平均，再在验证集上搜和 LR 的融合权重
```

| 预设 | 在上一行基础上的改动 |
| --- | --- |
| `base` | 原来的设置：128 字、只截开头、4 轮、patience 1、类别权重 |
| `sched` | 5 轮、patience 2，学习率能衰减下来 |
| `len256` | max_length 256，超长文本保留开头一半 + 结尾一半（zh.csv 只有 1.1% 超过 126 字，影响很小） |
| `fgm` | FGM 对抗训练，epsilon 1.0 |
| `ls` | label smoothing 0.1（诊断发现标签噪声多时有用） |
| `large` | 在 `ls` 的基础上换 `hfl/chinese-macbert-large`，lr 1e-5（需要约 16GB 显存） |
| `rbt3` | 在 `ls` 的基础上换 3 层的 `hfl/rbt3`，lr 5e-5，给 CPU 部署用 |

单独跑一次也可以：`python train.py --name mytry --max-length 256 --truncation head_tail --fgm-epsilon 1.0`，所有参数见 `python train.py -h`。

`evaluate.py` 打印的 95% 区间用来判断差距是否可靠：两个结果都落在对方区间里时，不能说谁更好。

### 第 2 步：模型压缩

```bash
cd 05-model-compression
python quantize.py              # 在验证集上比较 4 种 int8 量化方案，保留掉点最少里最快的
python distill.py --mode soft   # 可选。BiLSTM 学生；--mode label 是不蒸馏的对照，--mode hard 是老师案例的硬标签做法
python benchmark.py --extra-runs rbt3-s42   # 测试集 F1、模型大小、CPU 单条延迟，并给出是否值得用压缩模型
```

| 量化方案 | 哪些 Linear 层存 int8 |
| --- | --- |
| `all` | 全部，整层一个缩放系数（第一版的做法，在 MacBERT 上掉了 6.8 个点） |
| `per-channel` | 全部，每个输出通道一个缩放系数 |
| `keep-ffn-out` | 每层 FFN 的输出层（`output.dense`）保留 fp32，其余按通道量化 |
| `attention-only` | 只量化注意力里的层 |

BERT 的 FFN 输出层有少数数值极大的激活维度，整层共用一个缩放系数时其余维度几乎都被量化成 0，这是第一版掉点的原因。

`benchmark.py` 只在压缩模型的 Macro-F1 下降不超过 `--tolerance`（默认 0.005）且 CPU 上快 1.2 倍以上时才推荐它。
在 GPU 上部署时完整模型通常已经够快，压缩主要对 CPU 部署有意义。

`distill.py` 先用 BERT 算一遍全部训练集的 logits，再训练最多 15 轮，显卡会长时间满载；笔记本上可以跳过，页面上只是少一个 BiLSTM 选项。

### 第 3 步：前端

```bash
cd 06-app
python api.py            # 启动后打开 http://127.0.0.1:8090
```

`api.py` 同时提供预测接口（`/api/...`）和页面，页面是 `web/` 里的 React 项目，打包好的文件在 `web/dist`，已经提交进仓库，不装 Node 也能用。

- **单条识别**：四类示例一键试，显示类别、置信度、每一类的概率和耗时，最近 8 条记录保存在浏览器里
- **批量识别**：拖入 CSV（UTF-8 或 Excel 默认的 GBK 都行）或粘贴多行文本；有标注列时算准确率和 Macro-F1，可以只看判错或低置信的行，结果导出成 CSV
- **模型表现**：当前模型的验证/测试分数和 95% 区间、各类 F1、混淆矩阵、训练曲线、压缩对比
- 右上角切换浅色/深色；页面上方可以切换 `BERT`、`融合`、`BERT int8`、`BiLSTM`，只列出已经训练好的模型

`python api_test.py` 会把每个后端都请求一遍。

改页面需要 Node 20 以上：

```bash
cd 06-app/web
npm install
npm run dev              # 开发模式 http://127.0.0.1:5317，接口转发到 8090，要先开着 api.py
npm run build            # 改完后重新打包到 web/dist，api.py 用的是这里
```

## 结果

测试集 Macro-F1。改标后的测试集比原始测试集少了被删掉的样本，所以两轮的行数不同；95% 区间约 ±0.02。

| 阶段 | 模型 | 测试集 | Macro-F1 |
| --- | --- | --- | --- |
| 改标前 | base（原版设置） | 原始 742 行 | 0.9045 |
| 改标前 | 多种子 + LR 融合 | 原始 742 行 | 0.9138 |
| 第一轮改标（LR 复查，改 208 条、删 113 条） | fgm-s44 | 改标后 736 行 | 0.9114 |
| 第二轮改标（BERT 复查） | fgm-s43 | 改标后 726 行 | 0.9459 |

第二轮改标后的压缩对比（CPU，单条请求）：

| 模型 | Macro-F1 | 大小 | 延迟 |
| --- | --- | --- | --- |
| bert-fp32（fgm-s43） | 0.9459 | 390 MB | 19.2 ms |
| bert-int8（attention-only） | 0.9432 | 310 MB | 25.3 ms |
| rbt3-s42 | 0.9254 | 147 MB | 6.3 ms |

int8 不掉点，但单条请求的时间主要花在分词和 Python 上，CPU 上没有变快；rbt3 快 3 倍但低 2 个点。部署用完整的 fgm 模型。

## 和原版相比修掉的问题

原来的 `data_1`、`baseline_2`、`fasttext_3`、`bert_4` 改名为 `01-data` 到 `04-bert`，和课程案例的命名一致。

- `WEIGHT_FILES = 'pytorch_model.bin'` 是字符串，`any(... for name in WEIGHT_FILES)` 遍历的是单个字符，只要文件夹里有 `config.json` 和 `vocab.txt`，权重检查就会通过（即使没有权重文件）
- BERT 读取 LR、fastText 指标的路径（`data_1/`、`fasttext_3/`）和它们实际保存的路径（`data_1/data/`、`fasttext_3/models/`）不一致，三者的对比从来没打印出来
- `print_metrics` 忽略了 `heading`，测试集结果也印成 "Validation"
- 各目录导入方式不一致（相对导入和 `from config import` 混用）
- `prepare.py` 在导入时就读 `class.txt`，标签名在打印里写死
- fastText 的 `model.predict` 在 NumPy 2 下报 `copy=False` 错
- 从课程案例照搬时避开了：BiLSTM 取 `lstm_output[:, -1]`（右侧补齐时是 PAD 位置）、保存路径少 `/`、蒸馏评估用 micro F1
