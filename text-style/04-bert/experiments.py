import argparse
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent

# 每个预设都是在原始设置（config.py 默认值）上叠加的命令行参数
# 从上往下逐项累加，这样每一行和上一行只差一个改动，分数变化能归因到这一项
PRESETS = {
    'base': [],
    'sched': ['--epochs', '5', '--patience', '2'],
    'len256': ['--epochs', '5', '--patience', '2', '--max-length', '256', '--truncation', 'head_tail'],
    'fgm': ['--epochs', '5', '--patience', '2', '--max-length', '256', '--truncation', 'head_tail',
            '--fgm-epsilon', '1.0'],
    'ls': ['--epochs', '5', '--patience', '2', '--max-length', '256', '--truncation', 'head_tail',
           '--fgm-epsilon', '1.0', '--label-smoothing', '0.1'],
    'large': ['--epochs', '5', '--patience', '2', '--max-length', '256', '--truncation', 'head_tail',
              '--fgm-epsilon', '1.0', '--label-smoothing', '0.1',
              '--model-path', 'hfl/chinese-macbert-large', '--lr', '1e-5'],
    # 3 层的小模型，给 CPU 部署用；和 05 的 BiLSTM 学生比
    'rbt3': ['--epochs', '5', '--patience', '2', '--max-length', '256', '--truncation', 'head_tail',
             '--fgm-epsilon', '1.0', '--label-smoothing', '0.1', '--model-path', 'hfl/rbt3', '--lr', '5e-5'],
}


def main():
    """
    这里是每次跑一个情况，然后从上往下依次添加条件，依次跑
    :return:
    """
    parser = argparse.ArgumentParser(
        description='Run preset experiments over several seeds. Unknown options are passed to train.py.'
    )
    parser.add_argument('presets', nargs='+', choices=sorted(PRESETS))
    parser.add_argument('--seeds', nargs='+', type=int, default=[42, 43, 44])
    args, extra = parser.parse_known_args()
    for preset in args.presets:
        for seed in args.seeds:
            command = [sys.executable, str(HERE / 'train.py'), '--name', preset, '--seed', str(seed), *PRESETS[preset], *extra]
            print('\n$ ' + ' '.join(command), flush=True)
            result = subprocess.run(command, cwd=HERE)  # 等子进程结束
            if result.returncode != 0:  # 报错
                print(f'{preset} seed {seed} failed with exit code {result.returncode}', file=sys.stderr)
                return result.returncode
    print('\nDone. Compare with `python summarize.py`.')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
