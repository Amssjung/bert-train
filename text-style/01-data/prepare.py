import csv
import json
import os
import sys

import pandas as pd
from collections import Counter
from config import Config
from sklearn.model_selection import train_test_split

from common.io import read_labels

conf = Config()


def load_raw(path, known_labels):
    """
    取数据
    :param path: 数据路径
    :return: pandas形式，两列数据，一列文本，一列标签
    """
    with open(path, encoding='utf-8-sig', newline='') as f:
        # utf-8-sig是去掉文件开头可能存在的隐藏标记
        # newline=''是让python不要改换行符表示
        first = next(csv.reader(f))  # 读取第一行
    label = first[1].strip() if len(first) > 1 else ''  # 取到第一行的标签
    if label in known_labels:  # 如果第一行标签是真实标签，就开始读取
        frame = pd.read_csv(
            path,
            header=None,  # 没有表头
            names=['text', 'label'],
            encoding='utf-8-sig'
        )
    else:  # 如果标签不在真实标签里，那么第一行就是表头
        frame = pd.read_csv(path, encoding='utf-8-sig')
        frame = frame.iloc[:, :2].copy()  # 行都要，列只要前两列
        frame.columns = ['text', 'label']
    frame['text'] = frame['text'].astype('string')
    frame['label'] = frame['label'].astype('string')
    return frame


def clean(frame):
    """
    数据处理
    :param frame:pandas数据
    :return: 处理后的数据集和处理的内容
    """
    working = frame.copy()  # 先复制 不动原数据
    working['text'] = working['text'].fillna('').str.strip()
    # 空值填为空字符串，去掉空格
    working['label'] = working['label'].fillna('').str.strip()
    blank = (working['text'] == '') | (working['label'] == '')
    # 打标签，1或2成立就是True，
    dropped_blank = int(blank.sum())  # 计算空值数量
    working = working.loc[~blank].copy()
    # 去掉为空的行，~是反转布尔值，因为前面为空是True，丢掉要反转为False
    label_nunique = working.groupby('text', sort=False)['label'].nunique()
    # 按文本分组，统计同一个文本的不同标签值数量，sort=False表示按出现顺序排，不重排
    conflict_texts = set(label_nunique[label_nunique > 1].index)
    # 把标签种类大于1的文本抽出来，.index是取文本，因为左边是文本，右边是种类数量
    conflicts = working[working['text'].isin(conflict_texts)].copy()
    # 文本是多标签的内容就抽出来给conflicts，不是就给working
    working = working[~working['text'].isin(conflict_texts)].copy()
    before_dup = len(working)  # 统计除去多标签文本和空值后的数量
    working = working.drop_duplicates(['text', 'label'], keep='first')
    # 去掉重复行，只有列表内的都重复才去掉，keep是保留第一次出现的内容
    dropped_duplicate = before_dup - len(working)  # 记录重复行数
    working = working.reset_index(drop=True)  # 重排索引，drop表示旧索引也不要
    working['text_length'] = working['text'].str.len().astype(int)
    # 数文本长度
    stats = {
        'dropped_blank': dropped_blank,
        'dropped_duplicate_pairs': int(dropped_duplicate),
        'conflict_rows': int(len(conflicts)),
        'conflict_texts': int(conflicts['text'].nunique()) if len(conflicts) else 0
    }
    return working, conflicts.reset_index(drop=True), stats


def length_by_label(frame):
    """
    统计文本长度
    :param frame: 带text_length的数据集
    """
    grouped = frame.groupby('label', sort=False)['text_length']
    # 按标签分组，统计文本长度
    summary = grouped.agg(
        count='size',  # 行数
        mean='mean',  # 均值
        std='std',  # 标准差
        min='min',  # 最短长度
        p50=lambda s: s.quantile(0.50),  # 中位数
        p90=lambda s: s.quantile(0.90),  # 90百分位数
        # .quantile表示先把长度从小到大排好
        p95=lambda s: s.quantile(0.95),  # 95百分位数
        p99=lambda s: s.quantile(0.99),  # 99百分位数
        max='max'  # 最大长度
    )
    return summary.reset_index()  # 还原label，刚放到索引上去了，现在放回去


def split_frame(frame, conf):
    """
    拆分训练，验证，测试集
    :param frame: 数据集
    :param conf: config
    """
    train, holdout = train_test_split(
        frame,
        test_size=conf.holdout_ratio,
        random_state=conf.seed,
        stratify=frame['label']
    )
    val, test = train_test_split(
        holdout,
        test_size=conf.val_within_holdout,
        random_state=conf.seed,
        stratify=holdout['label']
    )
    return (
        train.reset_index(drop=True),
        val.reset_index(drop=True),
        test.reset_index(drop=True)
    )


def load_fixes(path, labels):
    """
    读人工复查结果：text 列定位样本，new_label 填新标签或 drop，空着的行不改
    Excel 另存时可能存成 GBK，所以 UTF-8 读不了再试 GBK
    """
    if not path.exists():
        return {}
    try:
        sheet = pd.read_csv(path, encoding='utf-8-sig', dtype=str)
    except UnicodeDecodeError:  # 如果失败就换成gbk解码
        sheet = pd.read_csv(path, encoding='gbk', dtype=str)
    if not {'text', 'new_label'} <= set(sheet.columns):  # 保证列名正确
        raise ValueError(f'{path} needs the columns text and new_label')
    sheet = sheet.fillna('')  # 空值转成空字符串
    sheet['text'] = sheet['text'].str.strip()  # 去空格转字符
    sheet['new_label'] = sheet['new_label'].str.strip()
    sheet = sheet[sheet['new_label'] != '']  # 如果是空就丢掉，因为不改，这里只要不是空的
    invalid = sorted(set(sheet['new_label']) - set(labels) - {'drop'})
    # 看有没有不在真实标签中的新添加标签
    if invalid:  # 保证改后标签不变
        raise ValueError(f'{path} has unknown new_label values {invalid}; use one of {labels} or drop')
    return dict(zip(sheet['text'], sheet['new_label']))  # 打包成字典，唯一匹配不会出错


def apply_fixes(frame, fixes):
    """
    改标签或删行，返回改后的数据和改动数量
    """
    if not fixes:
        return frame, {'relabelled': 0, 'dropped': 0}
    new = frame['text'].map(fixes)  # 按文本去改后的字典fixes里查标签
    dropped = new == 'drop'  # 匹配赋值，确定要删的样本
    relabelled = new.notna() & ~dropped & (new != frame['label'])
    # .notna表示去掉没出现在修改表里的样本，~dropped表示去掉要删的样本，
    # 后面是新标签和原标签不一样的样本，原标签是数据里的，确保是更改，这里是and
    fixed = frame.copy()
    fixed.loc[relabelled, 'label'] = new[relabelled]  # 按标签索引取出来赋新标签
    fixed = fixed.loc[~dropped].reset_index(drop=True)  # drop的提出来丢掉
    return fixed, {'relabelled': int(relabelled.sum()), 'dropped': int(dropped.sum())}


def _counts(frame):
    """
    :param frame:数据集
    :return: 标签对应的行数
    """
    return {label: int(count) for label, count in frame['label'].value_counts().items()}


def profile_payload(raw, cleaned, clean_stats, parts):
    """
    :return: 处理前后的全部数据
    """
    train, val, test = parts
    return {
        "raw_rows": int(len(raw)),
        "clean_rows": int(len(cleaned)),
        "cleaning": clean_stats,
        "label_counts": _counts(cleaned),
        "length_overall": {
            "mean": float(cleaned["text_length"].mean()),
            "std": float(cleaned["text_length"].std()),
            "min": int(cleaned["text_length"].min()),
            "p50": float(cleaned["text_length"].quantile(0.50)),
            "p95": float(cleaned["text_length"].quantile(0.95)),
            "p99": float(cleaned["text_length"].quantile(0.99)),
            "max": int(cleaned["text_length"].max()),
        },
        "length_by_label": length_by_label(cleaned).to_dict(orient="records"),
        # 长度表变成字典形式
        "share_longer_than": {
            str(limit): float((cleaned["text_length"] > limit).mean())
            for limit in (126, 254, 510)
        },  # 找字符长度过长的比例
        # 126/254/510 是 max_length 128/256/512 去掉 [CLS] [SEP] 后能放下的字数
        "split_sizes": {
            "train": int(len(train)),
            "val": int(len(val)),
            "test": int(len(test)),
        },
        "split_counts": {
            "train": _counts(train),
            "val": _counts(val),
            "test": _counts(test),
        },
    }


def write_outputs(conf, cleaned, conflicts, parts, payload, original_test=None):
    conf.processed_dir.mkdir(parents=True, exist_ok=True)
    columns = ['text', 'label']
    cleaned[columns].to_csv(conf.processed_dir / 'clean.csv', index=False)
    train, val, test = parts
    original_path = conf.processed_dir / 'test_original.csv'  # 标签改动之前的测试集
    if original_test is not None:
        original_test[columns].to_csv(original_path, index=False)
    elif original_path.exists():  # 如果改了标签还有之前的测试，就删掉
        original_path.unlink()
    train[columns].to_csv(conf.processed_dir / "train.csv", index=False)
    val[columns].to_csv(conf.processed_dir / "val.csv", index=False)
    test[columns].to_csv(conf.processed_dir / "test.csv", index=False)
    if len(conflicts):
        conflicts[columns].to_csv(conf.processed_dir / "conflicts.csv", index=False)
    (conf.processed_dir / 'profile.json').write_text(
        json.dumps(payload, ensure_ascii=False, indent=2),
        encoding='utf-8'
    )  # 把profile_payload返回的字典写成json保存


def print_report(raw, cleaned, clean_stats, payload, labels):
    """
    打印数据，这里纯是为了清晰好看，看起来一大堆东西，不重要
    """
    print(cleaned[['text', 'label']].head())
    print(f'\nTotal number of rows:{len(raw)}')
    raw_counts = Counter(raw['label'].fillna('').str.strip())
    for label, count in raw_counts.items():
        percent = (count / len(raw)) * 100 if len(raw) else 0
        print(f'Label {label} has {count} samples')
        print(f'Label {label} has {percent:.2f}% of the samples')
    print("\nCleaning:")
    print(f"Blank rows dropped: {clean_stats['dropped_blank']}")
    print(f"Exact duplicate pairs dropped: {clean_stats['dropped_duplicate_pairs']}")
    print(
        f"Conflicting texts held out: {clean_stats['conflict_texts']} "
        f"({clean_stats['conflict_rows']} rows)"
    )
    print(f"Rows after cleaning: {len(cleaned)}")
    print("\nText length by label:")
    summary = length_by_label(cleaned)
    with pd.option_context("display.max_columns", 20, "display.width", 120):
        print(summary.to_string(index=False, float_format=lambda value: f"{value:.2f}"))
    short = cleaned[cleaned["text_length"] <= 2]
    long = cleaned[cleaned["text_length"] >= 200]
    print(f"\nTexts of length 1 or 2: {len(short)}")
    if len(short):
        print(short.groupby("label").size().to_string())
        print(short[["label", "text_length", "text"]].head(30).to_string(index=False))
    print(f"\nTexts of length 200 or more: {len(long)}")
    if len(long):
        print(long.groupby("label").size().to_string())
        preview = long.sort_values("text_length", ascending=False).head(8)
        for row in preview.itertuples(index=False):
            snippet = row.text[:40].replace("\n", " ")
            print(f"  {row.label}\t{row.text_length}\t{snippet}")
    print("\nShare of texts longer than the BERT budget (Chinese BERT is roughly one token per character):")
    for limit, share in payload["share_longer_than"].items():
        print(f"  > {limit} chars: {share:.2%}")
    fixes = payload.get("label_fixes")
    if fixes:
        print("\nLabel fixes from label_fixes*.csv (applied after splitting, so every split keeps the same rows):")
        for name, change in fixes.items():
            print(f"  {name}: {change['relabelled']} relabelled, {change['dropped']} dropped")
    print("\nStratified split (seed 42, 8:1:1):")
    for name in ("train", "val", "test"):
        counts = payload["split_counts"][name]
        size = payload["split_sizes"][name]
        detail = ", ".join(f"{label} {counts.get(label, 0)}" for label in labels)
        print(f"  {name}: {size} ({detail})")


def main():
    """
    拼流程
    """
    path = conf.data_path
    if not os.path.exists(path):
        print(f'Missing data file: {path}', file=sys.stderr)
        print('Put zh.csv there. A header row is optional.', file=sys.stderr)
        return 1
    try:
        labels = read_labels(conf.class_path)
    except FileNotFoundError as error:
        print(error, file=sys.stderr)
        return 1
    raw = load_raw(path, set(labels))
    cleaned, conflicts, clean_stats = clean(raw)
    unknown = sorted(set(cleaned['label']) - set(labels))
    # 清洗后的标签与真实标签做集合减法，看有没有没见过的标签，sorted排成列表
    if unknown:
        print(f'Unexpected labels: {unknown}', file=sys.stderr)
        return 1
    fixes = {}  # 改标签和洗标签在这里的判断类似
    for fixes_path in conf.fixes_paths():
        try:
            round_fixes = load_fixes(fixes_path, labels)
        except ValueError as error:
            print(error, file=sys.stderr)
            return 1
        unmatched = len(set(round_fixes) - set(cleaned['text']))
        if unmatched:
            print(f'Warning: {unmatched} rows of {fixes_path.name} match no text in zh.csv and are ignored. '
                  'Excel turns texts that start with - = + @ into #NAME?; fix those rows by hand.', file=sys.stderr)
        fixes.update(round_fixes)  # 后一轮复查覆盖前一轮
    # 先按原标签切分再改标签：改标前后 test 是同一批样本，分数才能对比
    parts = split_frame(cleaned, conf)
    original_test = None
    fix_stats = {}
    if fixes:
        original_test = parts[2]  # 别对错了，这里是train，val，test
        fixed_parts = []
        for name, part in zip(('train', 'val', 'test'), parts):
            part, fix_stats[name] = apply_fixes(part, fixes)  # 如果要改那就换新
            fixed_parts.append(part)
        parts = tuple(fixed_parts)
        cleaned, _ = apply_fixes(cleaned, fixes)
    payload = profile_payload(raw, cleaned, clean_stats, parts)
    if fixes:
        payload['label_fixes'] = fix_stats
    write_outputs(conf, cleaned, conflicts, parts, payload, original_test)
    print_report(raw, cleaned, clean_stats, payload, labels)
    print(f"\nWrote splits under {conf.processed_dir}")
    return 0


if __name__ == '__main__':
    raise SystemExit(main())  # return 1 退出 0 go
