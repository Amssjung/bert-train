# text-style：中文文本风格分类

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
└── 06-app/                 predictor + Flask 接口 + Streamlit 页面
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

`data/` 和 `*.csv` 在 `.gitignore` 里。要把数据提交进仓库，需要强制添加：

```bash
git add -f text-style/01-data/data/zh.csv text-style/01-data/data/class.txt
```

## 运行顺序

### 第 0 步：数据与诊断（CPU 就能跑）

```bash
cd 01-data && python prepare.py            # 清洗、切分，打印长度分布和超出 128/256/512 的比例
cd ../02-baseline && python linear.py      # LR 验证集结果；--no-style 只用 TF-IDF，用来看风格特征有没有用
python cv_diagnose.py                      # 5 折交叉验证：F1 的波动范围、最常混淆的类别、疑似错标样本
cd ../03-fasttext && python fasttext_baseline.py
```

`cv_diagnose.py` 会写 `02-baseline/models/suspected_label_errors.csv`：模型在没见过某条样本时，给它的标注标签的概率低于 0.1。
优先人工看这些样本，如果大部分确实标错了，先修数据比调模型更有效。

### 第 1 步：BERT 实验（GPU）

把 `chinese-macbert-base` 放在 `04-bert/` 下（和以前一样），或者用 `--model-path hfl/chinese-macbert-base` 直接从 Hugging Face 下载。

```bash
cd 04-bert
python experiments.py base sched len256 fgm ls --seeds 42 43 44   # 每个预设 3 个种子
python summarize.py                                               # 按验证集均值选最好的，写 models/best_run.txt
python evaluate.py                                                # 测试集：F1、95% 置信区间、错例 test_errors.csv
python ensemble.py                                                # 在验证集上搜 BERT 与 LR 的融合权重
```

| 预设 | 在上一行基础上的改动 |
| --- | --- |
| `base` | 原来的设置：128 字、只截开头、4 轮、patience 1、类别权重 |
| `sched` | 5 轮、patience 2，学习率能衰减下来 |
| `len256` | max_length 256，超长文本保留开头一半 + 结尾一半 |
| `fgm` | FGM 对抗训练，epsilon 1.0 |
| `ls` | label smoothing 0.1（诊断发现标签噪声多时有用） |
| `large` | 换 `hfl/chinese-macbert-large`，lr 1e-5（需要约 16GB 显存） |

单独跑一次也可以：`python train.py --name mytry --max-length 256 --truncation head_tail --fgm-epsilon 1.0`，所有参数见 `python train.py -h`。

`evaluate.py` 打印的 95% 区间用来判断差距是否可靠：两个结果都落在对方区间里时，不能说谁更好。

### 第 2 步：模型压缩

```bash
cd 05-model-compression
python quantize.py              # int8 动态量化（CPU 推理）
python distill.py --mode soft   # BiLSTM 学生；--mode label 是不蒸馏的对照，--mode hard 是老师案例的硬标签做法
python benchmark.py             # 测试集 F1、模型大小、CPU 单条延迟，并给出是否值得用压缩模型
```

`benchmark.py` 只在压缩模型的 Macro-F1 下降不超过 `--tolerance`（默认 0.005）且 CPU 上快 1.2 倍以上时才推荐它。
在 GPU 上部署时完整模型通常已经够快，压缩主要对 CPU 部署有意义。

### 第 3 步：前端

开两个终端：

```bash
cd 06-app
python api.py            # Flask 接口，http://127.0.0.1:8090
streamlit run app.py     # 页面，浏览器打开终端里提示的地址
```

页面有三个标签页：单条识别（四类示例、概率条形图、耗时）、批量识别（上传带 `text` 列的 CSV，有 `label` 列时显示准确率和 Macro-F1，可下载结果）、模型对比（`benchmark.py` 的结果）。
左侧可以切换 `bert`、`bert-int8`、`bilstm`、`ensemble`，只列出已经训练好的模型。`python api_test.py` 会把每个后端都请求一遍。

## 和原版相比修掉的问题

原来的 `data_1`、`baseline_2`、`fasttext_3`、`bert_4` 改名为 `01-data` 到 `04-bert`，和课程案例的命名一致。

- `WEIGHT_FILES = 'pytorch_model.bin'` 是字符串，`any(... for name in WEIGHT_FILES)` 遍历的是单个字符，只要文件夹里有 `config.json` 和 `vocab.txt`，权重检查就会通过（即使没有权重文件）
- BERT 读取 LR、fastText 指标的路径（`data_1/`、`fasttext_3/`）和它们实际保存的路径（`data_1/data/`、`fasttext_3/models/`）不一致，三者的对比从来没打印出来
- `print_metrics` 忽略了 `heading`，测试集结果也印成 "Validation"
- 各目录导入方式不一致（相对导入和 `from config import` 混用）
- `prepare.py` 在导入时就读 `class.txt`，标签名在打印里写死
- fastText 的 `model.predict` 在 NumPy 2 下报 `copy=False` 错
- 从课程案例照搬时避开了：BiLSTM 取 `lstm_output[:, -1]`（右侧补齐时是 PAD 位置）、保存路径少 `/`、蒸馏评估用 micro F1
