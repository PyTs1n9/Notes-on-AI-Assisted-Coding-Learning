"""Acceptance checks for the four short practice papers, run with the learner's interpreter."""
import argparse
import ast
import json
import re
from pathlib import Path

BASE = Path(__file__).resolve().parent
STAGE = BASE / 'payload'
DATA = Path('D:/Code/HuaWeiBei/dataset/student-mat.csv')
PAPERS = {'试题ez': 'J', '试题new': 'S', '试题03': 'Q', '试题04': 'R', '试题05': 'V', '试题06': 'W'}
TOKEN = re.compile(r'__[JSQRVW]\d{2}_\d{2}__')


def check_layout():
    published = set()
    for paper, prefix in PAPERS.items():
        folder = STAGE / paper / '试题'
        assert folder.is_dir(), f'练习卷尚未构建：{folder}'
        (document,) = folder.glob('*.md')
        body = document.read_text(encoding='utf-8')
        scripts = sorted((folder / '作答').glob('*.py'))
        assert len(scripts) == 6, paper
        points = [int(p) for p in re.findall(r'^\| `__[JSQRVW]\d{2}_\d{2}__` \| .*? \| (\d+) \|$', body, re.M)]
        assert len(points) == 18 and sum(points) == 100, (paper, points)
        listing = re.findall(r'^\| \[([JSQRVW]\d{2})\]\(作答/\1\.py\) \| .*? \| 3 \| (\d+) \| (\d+) 分钟 \|$', body, re.M)
        assert len(listing) == 6 and sum(int(row[2]) for row in listing) == 60, (paper, listing)
        for pos, (script, row) in enumerate(zip(scripts, listing)):
            assert script.stem == row[0] == f'{prefix}{pos + 1:02}', (paper, script)
            assert sum(points[pos * 3:pos * 3 + 3]) == int(row[1]), (script, row)
            source = script.read_text(encoding='utf-8')
            ast.parse(source, filename=str(script))
            tokens = [f'__{script.stem}_{i:02d}__' for i in range(1, 4)]
            assert TOKEN.findall(source) == tokens, (script, TOKEN.findall(source))
            assert not published.intersection(tokens), script
            published.update(tokens)
        assert set(TOKEN.findall(body)) == {t for t in published if t.startswith(f'__{prefix}')}
        assert not any(p.name in ('outputs', '参考实现', '标准答案', '实跑证据') for p in folder.rglob('*')), paper
    assert len(published) == 108, len(published)
    print('卷面检查通过：6 卷 / 36 题 / 108 个唯一空位，各卷 100 分、60 分钟。')


def check_results(repacked=False):
    import numpy as np
    import pandas as pd
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, average_precision_score, confusion_matrix, f1_score, fbeta_score, precision_score, recall_score
    from sklearn.model_selection import StratifiedKFold, train_test_split
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    raw = pd.read_csv(DATA, sep=';')
    labels = (raw.G3 < 10).astype(int)

    def file(q, name):
        alias = next(alias for alias, prefix in PAPERS.items() if q.startswith(prefix))
        outputs = BASE / 'unpacked' / alias / '试题/作答/outputs' if repacked else BASE / 'run' / q / 'outputs'
        found = outputs / name
        assert found.is_file(), (q, found)
        return found

    def fixture(q, name):
        alias = next(alias for alias, prefix in PAPERS.items() if q.startswith(prefix))
        return STAGE / alias / '试题' / 'data' / name

    def table(q, name):
        return pd.read_csv(file(q, name))

    def report(q, name):
        return json.loads(file(q, name).read_text(encoding='utf-8'))

    def predict(features, seed, size, threshold=0.5, **model_options):
        X = raw[features]
        X_tr, X_te, y_tr, y_te = train_test_split(X, labels, stratify=labels, random_state=seed, test_size=size)
        pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, **model_options))
        pipe.fit(X_tr, y_tr)
        proba = pipe.predict_proba(X_te)[:, 1]
        return X_tr, X_te, y_tr, y_te, proba, (proba >= threshold).astype(int)

    j01 = table('J01', 'J01_bins.csv')
    for school, part in raw.groupby('school'):
        intervals = pd.cut(part.G3, bins=[-1, 5, 10, 15, 20])
        expected = intervals.value_counts(sort=False)
        section = j01[j01.school.eq(school)]
        assert section['count'].tolist() == expected.tolist()
        assert np.allclose(section.pct, np.trunc(expected * 10000 / len(part)) / 100)
    j02 = table('J02', 'J02_check.csv').set_index('G3')
    assert j02.risk_label.loc[[0, 9, 10]].tolist() == [1, 1, 0]
    assert j02.absences.loc[9] == 30 and j02.absences.loc[10] == j02.absences.median()
    assert j02.index.notna().all()
    j03 = report('J03', 'J03_split.json')
    base_features = ['studytime', 'failures', 'traveltime', 'age']
    X_tr, X_te, y_tr, y_te, _, _ = predict(base_features, 23, 0.25)
    probe_scaler = StandardScaler().fit(X_tr)
    assert j03['train_rows'] == len(X_tr) and j03['test_rows'] == len(X_te)
    assert j03['train_positive'] == int(y_tr.sum()) and j03['test_positive'] == int(y_te.sum())
    assert np.allclose(j03['train_center'], 0) and np.allclose(j03['test_center'], probe_scaler.transform(X_te).mean(axis=0))
    assert not np.allclose(j03['test_center'], 0)
    j04 = report('J04', 'J04_metrics.json')
    _, _, _, truth, _, flags = predict(base_features, 17, 0.25)
    assert np.isclose(j04['accuracy'], accuracy_score(truth, flags))
    assert np.isclose(j04['recall'], recall_score(truth, flags))
    j05 = table('J05', 'J05_thresholds.csv')
    _, _, _, truth, proba, _ = predict(base_features, 31, 0.25)
    echo = pd.read_csv(fixture('J05', 'J05_概率_模拟.csv'), sep=';')
    for name, y, p in [('test', truth.to_numpy(), proba), ('check', echo.actual.to_numpy(), echo.probability.to_numpy())]:
        for row in j05[j05.source.eq(name)].itertuples():
            marked = p >= row.threshold
            assert (row.alerts, row.false_negative, row.false_positive) == (int(marked.sum()), int(((y == 1) & ~marked).sum()), int(((y == 0) & marked).sum()))
    assert j05['threshold'].tolist() == [0.35, 0.50, 0.35, 0.50]
    j06 = report('J06', 'J06_chat.json')
    assert [m['role'] for m in j06['messages']] == ['user'] and j06['reply'].strip()
    assert j06['finish_reason'] in {'stop', 'length'}

    s01 = table('S01', 'S01_missing.csv')
    sample = pd.read_csv(fixture('S01', 'S01_缺失_模拟.csv'), sep=';')
    for name, source in [('raw', raw), ('check', sample)]:
        section = s01[s01.source.eq(name)]
        counts = source.isna().sum().sort_values(ascending=False, kind='stable')
        assert section.field.tolist() == list(counts.index)
        assert section['count'].tolist() == counts.tolist()
        assert np.allclose(section.pct, counts.to_numpy() * 100 / len(source))
    s02 = table('S02', 'S02_filled.csv')
    sample = pd.read_csv(fixture('S02', 'S02_填补_模拟.csv'), sep=';').dropna(subset=['G3'])
    assert not s02.isna().any().any() and len(s02) == len(sample)
    assert s02.loc[s02.G3.eq(0), 'school'].item() == 'GP'
    assert np.isclose(s02.loc[s02.G3.eq(0), 'studytime'].item(), sample.studytime.mean())
    s03 = table('S03', 'S03_unseen.csv').set_index('case_id')
    onehot = s03.filter(regex=r'^cat__school_')
    assert list(onehot.columns) == ['cat__school_GP', 'cat__school_MS']
    assert onehot.sum(axis=1).to_dict() == {'A': 1.0, 'B': 0.0, 'C': 1.0}
    assert np.isfinite(s03.to_numpy()).all() and s03.filter(regex=r'^num__').shape[1] == 2
    s04 = table('S04', 'S04_metrics.csv')
    assert list(s04.model) == ['LogisticRegression', 'LightGBM']
    assert s04.n_test.nunique() == 1 and s04.positive_test.nunique() == 1
    from lightgbm import LGBMClassifier
    X = raw[['studytime', 'traveltime', 'age']].assign(ever_failed=raw.failures.gt(0).astype(int))
    X_tr, X_te, y_tr, y_te = train_test_split(X, labels, stratify=labels, random_state=29, test_size=0.25)
    s04_models = [make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)), LGBMClassifier(n_estimators=50, num_leaves=7, random_state=29, n_jobs=1, verbosity=-1)]
    for row, model in zip(s04.itertuples(), s04_models):
        guess = model.fit(X_tr, y_tr).predict(X_te)
        assert row.n_test == len(X_te) and row.positive_test == y_te.sum()
        assert np.isclose(row.f1, f1_score(y_te, guess)) and np.isclose(row.recall, recall_score(y_te, guess))
    s05 = table('S05', 'S05_gain_top3.csv')
    assert len(s05) == 3 and s05.feature.is_unique and s05.gain.is_monotonic_decreasing
    assert (s05.gain > 0).all() and not np.allclose(s05.gain, np.round(s05.gain))
    s06 = report('S06', 'S06_chat.json')
    assert s06['messages'][0]['role'] == 'system' and s06['messages'][1]['role'] == 'user'
    payload = json.loads(s06['messages'][1]['content'].split('\n', 1)[1])
    assert payload == json.loads(fixture('S06', 'S06_画像_模拟.json').read_text(encoding='utf-8'))
    assert s06['reply'].strip() and s06['finish_reason'] in {'stop', 'length'}

    q01 = table('Q01', 'Q01_grade_audit.csv').set_index(['source', 'school'])
    assert q01.loc[('check', 'GP'), ['rows', 'valid', 'invalid', 'invalid_pct']].tolist() == [4, 2, 2, 50.0]
    assert q01.loc[('check', 'MS'), ['rows', 'valid', 'invalid']].tolist() == [3, 1, 2]
    assert np.isclose(q01.loc[('check', 'MS'), 'invalid_pct'], 200 / 3)
    assert q01.loc['raw', 'invalid'].eq(0).all()
    q02 = table('Q02', 'Q02_absence_check.csv').set_index('case_id')
    assert 'H' not in q02.index and not q02.G3.isna().any()
    assert q02.loc['C', 'absences'] == 30 and not q02.loc['C', 'replaced_absence']
    assert q02.loc['D', 'replaced_absence'] and q02.loc['G', 'filled_absence'] and q02.loc['G', 'replaced_absence']
    assert (q02.loc[['D', 'G'], 'absences'] == 30).all()
    q03 = table('Q03', 'Q03_splits.csv')
    assert q03.split.tolist() == ['train', 'valid', 'test']
    assert q03.rows.sum() == len(raw) and q03.positive.sum() == labels.sum()
    assert np.allclose(q03.positive_rate, q03.positive / q03.rows)
    assert q03.combined_flag.sum() == (raw.failures.gt(0) & raw.studytime.le(2)).sum()
    q04 = table('Q04', 'Q04_valid_policy.csv')
    q04_end = report('Q04', 'Q04_test.json')
    feasible = q04[q04.alerts.le(q04_end['alert_budget'])]
    assert 1 < len(feasible) < len(q04), q04
    best = max(feasible.itertuples(), key=lambda row: (row.recall, row.threshold))
    assert q04_end['threshold'] == best.threshold
    dev_X, test_X, dev_y, test_y = train_test_split(raw[base_features], labels, stratify=labels, test_size=0.20, random_state=43)
    train_X, valid_X, train_y, valid_y = train_test_split(dev_X, dev_y, stratify=dev_y, test_size=0.25, random_state=44)
    pipe = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(train_X, train_y)
    p = pipe.predict_proba(valid_X)[:, 1]
    for row in q04.itertuples():
        assert row.alerts == (p >= row.threshold).sum()
        assert np.isclose(row.recall, recall_score(valid_y, p >= row.threshold))
    on_test = pipe.predict_proba(test_X)[:, 1] >= best.threshold
    assert q04_end['alerts'] == on_test.sum() and q04_end['n_test'] == len(test_y)
    assert np.isclose(q04_end['recall'], recall_score(test_y, on_test))
    q05 = table('Q05', 'Q05_rank_check.csv')
    assert q05.sample_id.tolist() == ['X04', 'X03', 'X02']
    assert np.isclose(q05.probability.iloc[-1], 0.40)
    q05_actual = table('Q05', 'Q05_top3.csv')
    assert len(q05_actual) == 3 and q05_actual.probability.ge(0.40).all() and q05_actual.probability.is_monotonic_decreasing
    q06 = report('Q06', 'Q06_report.json')
    assert q06['checks'] == {'valid': True, 'wrong_id': False, 'blank_advice': False, 'extra_line': False}
    assert q06['raw'].strip() and q06['advice'].strip() and isinstance(q06['used_fallback'], bool)
    if not q06['used_fallback']:
        rows = q06['raw'].strip().splitlines()
        assert len(rows) == 2 and rows[0] == '样本：P03' and rows[1] == '建议：' + q06['advice']

    r01 = table('R01', 'R01_audit.csv').set_index('source')
    assert r01.loc['check', ['missing_rows', 'duplicate_rows', 'both']].tolist() == [3, 2, 1]
    assert r01.loc['raw', 'duplicate_rows'] == raw.duplicated().sum()
    r02 = table('R02', 'R02_school_check.csv').set_index('school')
    assert r02.loc['MS', ['total', 'high', 'within_school_rate', 'share_of_all_high']].tolist() == [2, 0, 0, 0]
    assert r02.loc['GP', ['total', 'high', 'share_of_all_high']].tolist() == [3, 2, 1]
    assert np.isclose(r02.loc['GP', 'within_school_rate'], 2 / 3)
    r03 = table('R03', 'R03_cv.csv')
    r03_test = report('R03', 'R03_test.json')
    assert set(zip(r03.C, r03.weight)) == {(c, w) for c in [0.2, 1.5, 8] for w in ['none', 'balanced']}
    winner = r03[r03['rank'].eq(1)].iloc[0]
    assert (r03_test['C'], r03_test['weight']) == (winner.C, winner.weight)
    assert np.isclose(winner.mean_cv_ap, r03.mean_cv_ap.max())
    train_X, test_X, train_y, test_y = train_test_split(raw[base_features], labels, stratify=labels, test_size=0.20, random_state=73)
    model = make_pipeline(StandardScaler(), LogisticRegression(C=winner.C, class_weight=None if winner.weight == 'none' else winner.weight, max_iter=1000))
    model.fit(train_X, train_y)
    assert r03_test['n_test'] == len(test_X)
    assert np.isclose(r03_test['test_ap'], average_precision_score(test_y, model.predict_proba(test_X)[:, 1]))
    r04 = report('R04', 'R04_reload.json')
    before = table('R04', 'R04_child_probability.csv')
    assert r04['same'] and r04['max_error'] <= 1e-10 and r04['rows'] == len(before) == 5
    import joblib
    trained = joblib.load(file('R04', 'R04_model.joblib'))
    assert list(trained.named_steps) == ['standardscaler', 'logisticregression']
    assert np.allclose(before.probability, trained.predict_proba(table('R04', 'R04_inputs.csv'))[:, 1], atol=1e-10, rtol=0)
    r05 = table('R05', 'R05_school_check.csv').set_index('school')
    assert r05.loc['GP', ['actual_high', 'false_negative', 'miss_rate']].tolist() == [2, 1, 0.5]
    assert r05.loc['MS', 'actual_high'] == 0 and pd.isna(r05.loc['MS', 'miss_rate'])
    _, X_te, _, truth, _, flags = predict(base_features, 62, 0.25, class_weight='balanced')
    reality = pd.DataFrame({'school': raw.loc[X_te.index, 'school'], 'actual': truth, 'pred': flags})
    for row in table('R05', 'R05_test_by_school.csv').itertuples():
        b = reality[reality.school.eq(row.school)]
        _, _, fn, tp = confusion_matrix(b.actual, b.pred, labels=[0, 1]).ravel()
        assert (row.actual_high, row.false_negative) == (fn + tp, fn)
    r06 = report('R06', 'R06_report.json')
    assert r06['raw'].strip() and r06['final']['sample_id'] == 'P04' and r06['final']['advice'].strip()
    if not r06['used_fallback']:
        assert json.loads(r06['raw'])['sample_id'] == 'P04'
    script = BASE / 'unpacked/试题04/试题/作答/R06.py' if repacked else BASE / 'run/R06/R06.py'
    tree = ast.parse(script.read_text(encoding='utf-8'))
    node = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == 'parse_reply')
    module = ast.fix_missing_locations(ast.Module(body=[node], type_ignores=[]))
    scope = {'json': json}
    exec(compile(module, '<R06 格式回放>', 'exec'), scope)
    validate = scope['parse_reply']
    assert validate('{"sample_id":"P04","advice":" 复习错题 "}', 'P04') == '复习错题'
    for text in ('invalid json', '[]', '{"sample_id":"OTHER","advice":"复习"}', '{"sample_id":"P04","advice":" "}', '{"sample_id":"P04","advice":1}', '{"sample_id":"P04","advice":"复习","extra":1}'):
        assert validate(text, 'P04') is None, text
    v01 = table('V01', 'V01_patterns.csv').set_index('source')
    assert v01.loc['check'].tolist() == [1, 1, 1, 2]
    assert v01.loc['raw'].tolist() == [0, 0, 0, len(raw)]
    v02 = table('V02', 'V02_transitions.csv').set_index('source')
    assert v02.loc['check'].tolist() == [2, 1, 1]
    assert (v02.before_count - v02.after_count == v02.crossed_down).all()
    v03 = report('V03', 'V03_train_medians.json')
    v03_train, _ = train_test_split(raw[['studytime', 'absences']], test_size=0.25, stratify=labels, random_state=53)
    assert v03 == v03_train.median().to_dict()
    v03_out = table('V03', 'V03_filled.csv').set_index('case_id')
    assert v03_out.loc['G1', 'studytime'] == v03['studytime'] != 4
    assert v03_out.loc['G2', 'absences'] == v03['absences'] != 34.5
    v04 = table('V04', 'V04_weights.csv')
    assert v04.weight.tolist() == ['none', 'balanced']
    for r in v04.itertuples():
        _, _, _, truth, _, pred = predict(base_features, 57, 0.25, class_weight=None if r.weight == 'none' else r.weight)
        assert np.isclose(r.precision, precision_score(truth, pred, zero_division=0))
        assert np.isclose(r.recall, recall_score(truth, pred))
        assert r.false_negative == int(np.sum((truth == 1) & (pred == 0)))
    assert v04.false_negative.nunique() == 2
    v05 = table('V05', 'V05_check_errors.csv')
    assert v05.sample_id.tolist() == ['X02', 'X05'] and np.allclose(v05.gap, 0.01)
    v05_test = table('V05', 'V05_test_errors.csv')
    assert len(v05_test) == 2 and v05_test.actual.eq(1).all() and v05_test.gap.gt(0).all()
    v06 = report('V06', 'V06_batch.json')
    profiles = json.loads(fixture('V06', 'V06_批量画像_模拟.json').read_text(encoding='utf-8'))
    assert [r['sample_id'] for r in v06] == [p['sample_id'] for p in profiles]
    for record, other in zip(v06, reversed(profiles)):
        assert record['reply'].strip()
        (message,) = record['messages']
        assert message['role'] == 'user' and record['sample_id'] in message['content']
        assert other['sample_id'] not in message['content']
    w01 = table('W01', 'W01_counts.csv')
    assert w01[w01.source.eq('check')]['count'].tolist() == [2, 1, 0, 1]
    assert w01[w01.source.eq('raw')]['count'].sum() == len(raw)
    from PIL import Image
    with Image.open(file('W01', 'grade_distribution.png')) as image:
        # PNG stores an integer pixel-per-metre count, not a floating-point DPI.
        expected_dpi = round(150 / 0.0254) * 0.0254
        assert image.format == 'PNG' and image.width > 500 and np.isclose(image.info['dpi'], expected_dpi).all()
        image.verify()
    w02 = table('W02', 'W02_labels.csv').set_index('source')
    assert np.allclose(w02.loc['check'].to_numpy(float), [6, 4, 2, 4 / 6, 2 / 4])
    w03 = report('W03', 'W03_manifest.json')
    assert w03['features'] == ['studytime', 'failures', 'age', 'traveltime'] and w03['test_rows'] == 79
    assert w03['test_high'] == train_test_split(labels, test_size=0.20, stratify=labels, random_state=84)[1].sum()
    w04 = table('W04', 'W04_valid_scores.csv')
    w04_summary = report('W04', 'W04_selected.json')
    X_dev, X_test, y_dev, y_test = train_test_split(raw[base_features], labels, test_size=0.20, stratify=labels, random_state=85)
    X_tr, X_va, y_tr, y_va = train_test_split(X_dev, y_dev, test_size=0.25, stratify=y_dev, random_state=86)
    options = {'LR': make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
               'LightGBM': LGBMClassifier(n_estimators=35, num_leaves=7, n_jobs=1, verbosity=-1)}
    scores = {}
    for name, model in options.items():
        model.fit(X_tr, y_tr)
        scores[name] = average_precision_score(y_va, model.predict_proba(X_va)[:, 1])
    best = min(scores, key=lambda key: (-scores[key], key))
    assert scores.keys() == set(w04.model) and all(np.isclose(r.valid_ap, scores[r.model]) for r in w04.itertuples())
    assert w04_summary['winner'] == best and w04_summary['n_test'] == len(y_test)
    assert np.isclose(w04_summary['test_ap'], average_precision_score(y_test, options[best].predict_proba(X_test)[:, 1]))
    w05 = table('W05', 'W05_policy.csv')
    w05_list = table('W05', 'W05_profiles.csv')
    X_dev, X_test, y_dev, _ = train_test_split(raw[base_features], labels, test_size=0.20, stratify=labels, random_state=88)
    X_tr, X_va, y_tr, y_va = train_test_split(X_dev, y_dev, test_size=0.25, stratify=y_dev, random_state=89)
    policy_model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(X_tr, y_tr)
    p = policy_model.predict_proba(X_va)[:, 1]
    assert w05.threshold.tolist() == [0.30, 0.40, 0.50]
    assert all(np.isclose(row.valid_f2, fbeta_score(y_va, p >= row.threshold, beta=2)) for row in w05.itertuples())
    choice = max(w05.itertuples(), key=lambda row: (row.valid_f2, row.threshold)).threshold
    candidates = [(p, f'U{i:03}', i) for i, p in zip(X_test.index, policy_model.predict_proba(X_test)[:, 1]) if p >= choice]
    top = sorted(candidates, key=lambda x: (-x[0], x[1]))[:3]
    assert len(top) == len(w05_list) == 3
    assert w05_list.threshold.eq(choice).all() and w05_list.sample_id.tolist() == [r[1] for r in top]
    assert set(w05_list.columns) == {'sample_id', 'studytime', 'failures', 'probability', 'threshold'}
    assert np.allclose(w05_list.probability, [r[0] for r in top])
    w06 = report('W06', 'W06_report.json')
    profile = json.loads(fixture('W06', 'W06_预警画像_模拟.json').read_text(encoding='utf-8'))
    assert w06['raw_reply'].strip() == w06['final']['advice']
    assert w06['final']['alert'] is True and w06['final']['probability'] == w06['final']['threshold']
    assert all(w06['final'][k] == profile[k] for k in ('sample_id', 'probability', 'threshold'))
    assert json.loads(w06['messages'][0]['content'].split('\n', 1)[1]) == dict(profile, alert=True)
    retrievals = {'J06': j06, 'S06': s06, 'Q06': q06, 'R06': r06, 'W06': {'reply': w06['raw_reply']}}
    for q, value in retrievals.items():
        print(q, '本地回复', repr(value.get('reply', value.get('raw'))), '回退', value.get('used_fallback'))
    print('实跑产物检查通过：官方原表、模拟边界、跨进程重载和六道真实 GGUF 题（七次推理）。')


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--layout-only', action='store_true')
    args = parser.parse_args()
    check_layout()
    if not args.layout_only:
        check_results()
