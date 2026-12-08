"""按题号或阶段运行参考答案，默认产物写入本答案目录的 work。"""
import argparse
import importlib


STAGES = {
    'prep': (1, 10, 'prepare'),
    'ml': (11, 17, 'algorithms'),
    'class': (18, 25, 'classification'),
    'det': (26, 29, 'detection'),
    'app': (30, 33, 'app'),
    'report': (34, 35, 'delivery'),
}


def q_range(raw):
    if raw == 'all':
        return range(1, 36)
    if raw in STAGES:
        start, stop, _ = STAGES[raw]
        return range(start, stop + 1)
    try:
        parts = raw.split('-')
        start = int(parts[0])
        stop = int(parts[-1])
        if len(parts) > 2 or not 1 <= start <= stop <= 35:
            raise ValueError
    except ValueError:
        raise ValueError(f'无效的题号或阶段：{raw}') from None
    return range(start, stop + 1)


def main():
    parser = argparse.ArgumentParser(description='运行指定题号，先生成它依赖的前置成果。')
    parser.add_argument('selection', nargs='?', default='all',
                        help='例如 03、11-17 或 all/prep/ml/class/det/app/report')
    args = parser.parse_args()
    try:
        selection = q_range(args.selection)
    except ValueError as e:
        parser.error(str(e))
    for number in selection:
        for start, stop, module_name in STAGES.values():
            if start <= number <= stop:
                module = importlib.import_module(module_name)
                exercise = getattr(module, f'q{number:02d}')
                print(f'[第 {number:02d} 题]', flush=True)
                exercise()
                break


if __name__ == '__main__':
    main()
