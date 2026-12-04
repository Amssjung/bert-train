"""
生成人工复查表 models/label_review.csv，等同于 python cv_diagnose.py --all-splits
在 PyCharm 里直接运行这个文件即可，不用配置参数
"""
import sys

from cv_diagnose import main

if __name__ == '__main__':
    raise SystemExit(main(['--all-splits', *sys.argv[1:]]))
