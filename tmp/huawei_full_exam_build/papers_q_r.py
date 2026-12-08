from paper_core import Task, csv, ml_setup

Q03 = [
Task('分校对照无效成绩比例', '原始 CSV、`Q01_成绩_模拟.csv`',
     '把 `G3` 转成数值，保留 0–20 的整数。分别按学校统计原人数、有效人数、无效人数和无效百分数。原人数是本校校验前的行数，无效包含空值、文字、小数和越界。',
     '`Q01_grade_audit.csv`，含原表和样例两组数据。', '保留无效行来计算各校无效率，使用校验前分母。', '''
     import pandas as pd

     @@PATHS@@
     @@RAW@@
     check = pd.read_csv(data / 'Q01_成绩_模拟.csv', sep=';')
     rows = []
     for name, frame in [('raw', raw), ('check', check)]:
         for school, block in frame.groupby('school'):
             grade = @1@
             valid = @2@
             count = int(valid.sum())
             invalid = len(block) - count
             rows.append((name, school, len(block), count, invalid, @3@))
     result = pd.DataFrame(rows, columns=['source', 'school', 'rows', 'valid', 'invalid', 'invalid_pct'])
     result.to_csv(output / 'Q01_grade_audit.csv', index=False)
     print(result.to_string(index=False))
     ''', (('转换为数值，无法转换时记缺失', "pd.to_numeric(block['G3'], errors='coerce')"), ('0 到 20 的整数成绩条件', 'grade.between(0, 20) & grade.mod(1).eq(0)'), ('该校无效人数占该校原人数的百分数', 'invalid * 100 / len(block)'))),
Task('追踪同一缺勤值的两次处理', '原始 CSV、`Q02_缺勤_模拟.csv`',
     '删 `G3` 缺失行后，为每条记录记录 `filled_absence`，表示原缺勤是否为空。先用剩余行缺勤均值填空，取填补后整列中位数，再记录并替换严格超过 30 的值。同一记录可能既被填补又被替换。',
     '`Q02_absence_check.csv`，含原行标识、缺勤结果和两列处理标记。', '样例让均值超过 30，核验同一行如何同时进入两个处理掩码。', '''
     import pandas as pd

     @@PATHS@@
     @@RAW@@

     def process(frame):
         kept = frame.dropna(subset=['G3']).copy()
         before = kept['absences'].astype(float)
         kept['filled_absence'] = @1@
         filled = @2@
         kept['replaced_absence'] = @3@
         kept['absences'] = filled.mask(kept['replaced_absence'], filled.median())
         return kept

     for name, frame in [('raw', raw), ('check', pd.read_csv(data / 'Q02_缺勤_模拟.csv', sep=';'))]:
         result = process(frame)
         print(name, result[['filled_absence', 'replaced_absence']].sum().to_dict())
         if name == 'check':
             result.to_csv(output / 'Q02_absence_check.csv', index=False)
     ''', (('填补前缺勤为空的布尔标记', 'before.isna()'), ('以删 G3 缺失后缺勤列均值填补本列', 'before.fillna(before.mean())'), ('填补后缺勤严格超过 30 的布尔标记', 'filled.gt(30)'))),
Task('构造联合特征并划分三份数据', '原始 CSV',
     '衍生二值特征 `combined`，同时满足曾挂科且学习时间档位不超过 2 才标 1。第一步按风险标签分层划出 20% 测试集，第二步从余下的数据分层划出四分之一作验证集。',
     '`Q03_splits.csv`，输出训练、验证、测试的行数、正类率以及联合条件人数。', '两次分层的标签来源不同；联合特征要求两个条件同时成立。', '''
     import pandas as pd
     from sklearn.model_selection import train_test_split

     @@PATHS@@
     @@RAW@@
     X = raw[['studytime', 'failures', 'age']].assign(combined=@1@)
     y = raw['G3'].lt(10).astype(int)
     X_dev, X_test, y_dev, y_test = train_test_split(X, y, test_size=0.20, random_state=43, stratify=@2@)
     X_train, X_valid, y_train, y_valid = train_test_split(
         X_dev, y_dev, test_size=0.25, random_state=44, stratify=@3@)
     rows = []
     for name, features, labels in [('train', X_train, y_train), ('valid', X_valid, y_valid), ('test', X_test, y_test)]:
         rows.append((name, len(features), int(labels.sum()), labels.mean(), int(features['combined'].sum())))
     result = pd.DataFrame(rows, columns=['split', 'rows', 'positive', 'positive_rate', 'combined_flag'])
     result.to_csv(output / 'Q03_splits.csv', index=False)
     print(result.to_string(index=False))
     ''', (('曾挂科且学习档位不超过 2，结果为整数', "(raw['failures'].gt(0) & raw['studytime'].le(2)).astype(int)"), ('首次划分的分层标签', 'y'), ('第二次划分的分层标签', 'y_dev'))),
Task('有预警名额时在验证集选阈值', '原始 CSV',
     '训练完成后，在验证集试 0.25、0.35、0.40、0.50 四档阈值，概率达到阈值即预警。只保留预警人数不超过 20 的档位。优先选召回率更高的，召回率并列选较高阈值。最后只用选中的阈值评估测试集。',
     '`Q04_valid_policy.csv` 记录各档，`Q04_test.json` 记录最终阈值和测试召回率。', '验证集上加入名额约束与并列规则，测试集仅用于最终评估。', '''
     import json
     import pandas as pd
     from sklearn.linear_model import LogisticRegression
     from sklearn.metrics import recall_score
     from sklearn.model_selection import train_test_split
     from sklearn.pipeline import make_pipeline
     from sklearn.preprocessing import StandardScaler

     @@PATHS@@
     @@RAW@@
     @@FEATURES@@
     X_dev, X_test, y_dev, y_test = train_test_split(X, y, test_size=0.20, stratify=y, random_state=43)
     X_train, X_valid, y_train, y_valid = train_test_split(X_dev, y_dev, test_size=0.25, stratify=y_dev, random_state=44)
     model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(X_train, y_train)
     prob = model.predict_proba(X_valid)[:, 1]
     rows = []
     for threshold in (0.25, 0.35, 0.40, 0.50):
         pred = @1@
         rows.append((threshold, int(pred.sum()), recall_score(y_valid, pred, zero_division=0)))
     trials = pd.DataFrame(rows, columns=['threshold', 'alerts', 'recall'])
     budget = 20
     feasible = @2@
     selected = @3@
     threshold = float(selected['threshold'])
     test_pred = model.predict_proba(X_test)[:, 1] >= threshold
     result = {'threshold': threshold, 'alert_budget': budget, 'n_test': len(y_test),
               'alerts': int(test_pred.sum()), 'recall': recall_score(y_test, test_pred, zero_division=0)}
     trials.to_csv(output / 'Q04_valid_policy.csv', index=False)
     (output / 'Q04_test.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
     print(trials.to_string(index=False), '\\n' + str(result))
     ''', (('标记验证集达到阈值的位置，含等于', 'prob >= threshold'), ('保留验证集预警数不超过预算的行', "trials.loc[trials['alerts'].le(budget)]"), ('按召回率、阈值降序取首行', "feasible.sort_values(['recall', 'threshold'], ascending=False).iloc[0]"))),
Task('高风险名单遇到并列', '原始 CSV、`Q05_排序_模拟.csv`',
     '对真实测试集作概率预测，再用同一套名单规则核验模拟概率表。先筛出概率达到 0.40 的候选，概率降序、并列按匿名编号升序，最多取三条。排序使用原始概率精度。',
     '`Q05_top3.csv`、`Q05_rank_check.csv`，记录匿名编号和高风险概率。', '名单筛选的阈值含等号，并列恰在第三名附近。', ml_setup(47) + '''
@@PATHS@@
model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(X_train, y_train)
probability = @1@
scored = pd.DataFrame({'sample_id': [f'U{i:03}' for i in X_test.index], 'probability': probability})
check = pd.read_csv(data / 'Q05_排序_模拟.csv', sep=';')
for filename, frame in [('Q05_top3.csv', scored), ('Q05_rank_check.csv', check)]:
    candidates = @2@
    result = @3@
    result.to_csv(output / filename, index=False)
    print(filename, result.to_dict(orient='records'))
''', (('取测试样本的正类概率', 'model.predict_proba(X_test)[:, 1]'), ('保留概率达到 0.40 的记录', "frame.loc[frame['probability'].ge(0.40)]"), ('按概率降序、编号升序取三条', "candidates.sort_values(['probability', 'sample_id'], ascending=[False, True]).head(3)"))),
Task('检查两行回复，失败时回退', '本机 Qwen2 GGUF、`Q06_画像_模拟.json`',
     '发送给定的匿名画像。合格回复去掉首尾空白后恰为两行，第一行是 `样本：` 和正确编号，第二行以 `建议：` 开头，后面有非空文字。检查实际回复，失败时保存规则建议。',
     '`Q06_report.json`，保存提示词、原始回复、最终建议、回退标记与四种格式回放结果。', '增加确定性格式门槛和回退，模型偶然抢答或格式错误仍可验收。', '''
     import json

     @@PATHS@@
     @@LLM@@
     profile = json.loads((data / 'Q06_画像_模拟.json').read_text(encoding='utf-8'))
     sample_id = profile['sample_id']

     def valid(reply):
         lines = reply.strip().splitlines()
         return (len(lines) == 2 and @1@ and lines[1].startswith('建议：')
                 and bool(lines[1][3:].strip()))

     messages = [{'role': 'user', 'content': f"编号 {sample_id}，挂科 {profile['failures']} 次。仅输出两行：样本：编号，再换行写建议：一句建议。"}]
     llm = @@WEIGHT@@
     response = @@CHAT@@
     raw_reply = @2@
     accepted = valid(raw_reply)
     fallback = '先复习上一单元错题，再整理两道仍做错的题。'
     advice = @3@
     tests = {'valid': f'样本：{sample_id}\\n建议：复习错题', 'wrong_id': '样本：OTHER\\n建议：复习错题',
              'blank_advice': f'样本：{sample_id}\\n建议： ', 'extra_line': f'样本：{sample_id}\\n建议：复习错题\\n补充说明'}
     result = {'messages': messages, 'raw': raw_reply, 'used_fallback': not accepted,
               'advice': advice, 'checks': {key: valid(text) for key, text in tests.items()}}
     (output / 'Q06_report.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
     print(result)
     ''', (('核对第一行恰为给定样本编号行', "lines[0] == f'样本：{sample_id}'"), ('从聊天结果提取原始助手文本', "response['choices'][0]['message']['content']"), ('通过时取第二行的建议内容，否则用规则文本', "raw_reply.strip().splitlines()[1][3:].strip() if accepted else fallback"))),
]
Q03_DATA = {
    'Q01_成绩_模拟.csv': csv('''
        case_id;school;G3
        A;GP;0
        B;GP;20
        C;GP;13.5
        D;GP;缺考
        E;MS;9
        F;MS;21
        G;MS;
        '''),
    'Q02_缺勤_模拟.csv': csv('''
        case_id;absences;G3
        A;1;0
        B;5;9
        C;30;10
        D;31;12
        E;2;13
        F;123;15
        G;;16
        H;999;
        '''),
    'Q05_排序_模拟.csv': csv('''
        sample_id;probability
        X06;0.399
        X04;0.61
        X05;0.40
        X03;0.54
        X02;0.40
        X01;0.38
        '''),
    'Q06_画像_模拟.json': {'sample_id': 'P03', 'failures': 1},
}

R04 = [
Task('审计缺失与重复的交集', '原始 CSV、`R01_重复_模拟.csv`',
     '统计至少有一个空值的行、除第一次外的整行重复记录，以及同时符合两种条件的记录。重复判断使用表中全部字段。同一行可进入两个计数。',
     '`R01_audit.csv`，字段为 `source, missing_rows, duplicate_rows, both`。', '重复且缺失的那一行必须进入交集，两个计数不能直接相加。', '''
     import pandas as pd

     @@PATHS@@
     @@RAW@@
     check = pd.read_csv(data / 'R01_重复_模拟.csv', sep=';')
     rows = []
     for name, table in [('raw', raw), ('check', check)]:
         missing = @1@
         duplicate = @2@
         both = @3@
         rows.append((name, int(missing.sum()), int(duplicate.sum()), both))
     result = pd.DataFrame(rows, columns=['source', 'missing_rows', 'duplicate_rows', 'both'])
     result.to_csv(output / 'R01_audit.csv', index=False)
     print(result.to_string(index=False))
     ''', (('至少含一个空值的行掩码', 'table.isna().any(axis=1)'), ('除首条外的整行重复掩码', "table.duplicated(keep='first')"), ('同时缺失且重复的行数', 'int((missing & duplicate).sum())'))),
Task('区分校内预警率与高风险构成', '原始 CSV、`R02_学校_模拟.csv`',
     '先删缺失 `G3`，保留 0 分并构建风险标签。对每校报告高风险人数、校内高风险率（占本校总人数）和该校高风险人数占两校高风险总数的份额，两种比例用 0–1 小数。样例的一所学校没有正类。',
     '`R02_school_raw.csv` 和 `R02_school_check.csv`。', '并列呈现校内分母与全体正类分母，零正类学校仍有一行。', '''
     import pandas as pd

     @@PATHS@@
     @@RAW@@
     check = pd.read_csv(data / 'R02_学校_模拟.csv', sep=';')
     for name, frame in [('raw', raw), ('check', check)]:
         kept = frame.dropna(subset=['G3']).copy()
         kept['risk_label'] = @1@
         summary = kept.groupby('school')['risk_label'].agg(total='size', high='sum').reset_index()
         summary['within_school_rate'] = @2@
         summary['share_of_all_high'] = @3@
         summary.to_csv(output / f'R02_school_{name}.csv', index=False)
         print(name, summary.to_dict(orient='records'))
     ''', (('标出 G3 低于 10 的高风险记录并转为整数', "kept['G3'].lt(10).astype(int)"), ('高风险人数除以同校保留人数', "summary['high'] / summary['total']"), ('高风险人数除以两校高风险人数总和', "summary['high'] / summary['high'].sum()"))),
Task('训练集内搜索参数与类别权重', '原始 CSV',
     '用已给出的折内标准化管道。搜索逻辑回归正则强度参数 `C` 的三个候选，并同时比较默认权重和均衡权重。四折分层交叉验证只看训练集，按平均精确率 AP 选参数。测试集只用于最终 AP。',
     '`R03_cv.csv` 的六组结果与名次，`R03_test.json` 的所选参数与测试 AP。', '搜索对象是完整管道，预处理在每折重拟合，候选分数与最终测试分数分开。', '''
     import json
     import pandas as pd
     from sklearn.linear_model import LogisticRegression
     from sklearn.metrics import average_precision_score
     from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
     from sklearn.pipeline import make_pipeline
     from sklearn.preprocessing import StandardScaler

     @@PATHS@@
     @@RAW@@
     @@FEATURES@@
     X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, stratify=y, random_state=73)
     model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
     grid = {@1@: [0.2, 1.5, 8], 'logisticregression__class_weight': [None, 'balanced']}
     folds = StratifiedKFold(n_splits=4, shuffle=True, random_state=74)
     search = GridSearchCV(model, grid, scoring='average_precision', cv=folds, error_score='raise')
     search.fit(@2@)
     cv = search.cv_results_
     rows = [(p['logisticregression__C'], p['logisticregression__class_weight'] or 'none', s, r)
             for p, s, r in zip(cv['params'], cv['mean_test_score'], cv['rank_test_score'])]
     result = pd.DataFrame(rows, columns=['C', 'weight', 'mean_cv_ap', 'rank'])
     best = search.best_estimator_.named_steps['logisticregression']
     prob = search.predict_proba(X_test)[:, 1]
     report = {'C': best.C, 'weight': best.class_weight or 'none', 'n_test': len(y_test), 'test_ap': @3@}
     result.to_csv(output / 'R03_cv.csv', index=False)
     (output / 'R03_test.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
     print(result.to_string(index=False), '\\n' + str(report))
     ''', (('指定管道内逻辑回归的 C 参数键', "'logisticregression__C'"), ('搜索与重拟合能使用的数据', 'X_train, y_train'), ('用测试真实标签和正类概率计算 AP', 'average_precision_score(y_test, prob)'))),
Task('保存整条管道并跨进程复用', '原始 CSV、本题自己写出的模型与预测输入',
     '主进程训练标准化加逻辑回归的管道，保存整个对象。脚本自动启动自己的子进程，子进程只用模型文件和同样的五行原始特征恢复正类概率。比较保存前后结果，绝对误差不得超过 `1e-10`。练习只加载本题自产的模型。',
     '`R04_model.joblib`、`R04_inputs.csv`、`R04_child_probability.csv`、`R04_reload.json`。', '验证在全新进程中仅靠保存的整条管道就能处理原始特征。', '''
     import json
     import subprocess
     import sys
     import joblib
     import numpy as np
     import pandas as pd
     from sklearn.linear_model import LogisticRegression
     from sklearn.model_selection import train_test_split
     from sklearn.pipeline import make_pipeline
     from sklearn.preprocessing import StandardScaler

     @@PATHS@@
     model_file = output / 'R04_model.joblib'
     inputs_file = output / 'R04_inputs.csv'
     probability_file = output / 'R04_child_probability.csv'

     if '--reload' in sys.argv:
         recovered = @1@
         incoming = pd.read_csv(inputs_file)
         prob = @2@
         pd.DataFrame({'probability': prob}).to_csv(probability_file, index=False)
     else:
         @@RAW@@
         X = raw[['studytime', 'failures', 'traveltime', 'age']]
         y = raw['G3'].lt(10).astype(int)
         X_train, X_test, y_train, _ = train_test_split(X, y, test_size=0.20, stratify=y, random_state=59)
         model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(X_train, y_train)
         X_test.iloc[:5].to_csv(inputs_file, index=False)
         before = model.predict_proba(X_test.iloc[:5])[:, 1]
         @3@
         subprocess.run([sys.executable, '-E', str(Path(__file__).resolve()), '--reload'], check=True)
         after = pd.read_csv(probability_file)['probability'].to_numpy()
         result = {'rows': len(after), 'max_error': float(np.max(np.abs(after - before))),
                   'same': bool(np.allclose(before, after, atol=1e-10, rtol=0))}
         (output / 'R04_reload.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
         print(result)
     ''', (('从指定文件恢复整条管道', 'joblib.load(model_file)'), ('在子进程给原始特征预测正类概率', 'recovered.predict_proba(incoming)[:, 1]'), ('用指定路径保存完整已拟合管道', 'joblib.dump(model, model_file)'))),
Task('按校审计高风险漏报', '原始 CSV、`R05_漏报_模拟.csv`',
     '用带均衡类别权重的模型得到测试集类别。用原行索引对回学校，按学校统计实际高风险人数、漏报人数、漏报率。漏报率以该校实际高风险人数为分母。没有实际正类的学校输出空值。',
     '`R05_test_by_school.csv`、`R05_school_check.csv`。', '从全体召回扩展到分校漏报，新增分母为零与原行索引对齐的检验。', ml_setup(62) + '''
@@PATHS@@
model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, class_weight='balanced'))
model.fit(X_train, y_train)
scored = pd.DataFrame({'school': raw.loc[X_test.index, 'school'], 'actual': y_test, 'pred': model.predict(X_test)})
check = pd.read_csv(data / 'R05_漏报_模拟.csv', sep=';')
for filename, frame in [('R05_test_by_school.csv', scored), ('R05_school_check.csv', check)]:
    rows = []
    for school, block in frame.groupby('school'):
        positive = @1@
        missed = @2@
        miss_rate = @3@
        rows.append((school, int(positive), int(missed), miss_rate))
    result = pd.DataFrame(rows, columns=['school', 'actual_high', 'false_negative', 'miss_rate'])
    result.to_csv(output / filename, index=False)
    print(filename, result.to_dict(orient='records'))
''', (('本校真实标签为 1 的数量', "block['actual'].eq(1).sum()"), ('本校实际为 1 但预测为 0 的数量', "(block['actual'].eq(1) & block['pred'].eq(0)).sum()"), ('分母为正类人数，零正类时返回空值', "missed / positive if positive else None"))),
Task('请求 JSON 并校验字段', '本机 Qwen2 GGUF、`R06_画像_模拟.json`',
     '向本地模型请求 JSON 对象。允许通过的对象只能有 `sample_id`、`advice` 两个键，编号等于输入，建议是去掉首尾空白后仍非空的字符串。解析或核对失败时采用规则建议，保留原始回复。',
     '`R06_report.json`，含消息、原文、校验后产物和回退标记。', '在生成时请求 JSON，生成后独立检查字典结构、字段值和类型。', '''
     import json

     @@PATHS@@
     @@LLM@@

     def parse_reply(text, sample_id):
         try:
             parsed = @1@
         except ValueError:
             return None
         if not isinstance(parsed, dict) or set(parsed) != {'sample_id', 'advice'}:
             return None
         advice = parsed['advice']
         if @2@ and isinstance(advice, str) and advice.strip():
             return advice.strip()
         return None

     profile = json.loads((data / 'R06_画像_模拟.json').read_text(encoding='utf-8'))
     sample_id = profile['sample_id']
     messages = [{'role': 'user', 'content': f"编号 {sample_id}，学习时间档位 {profile['studytime']}。输出 JSON 对象，含 sample_id 和中文建议 advice。"}]
     llm = @@WEIGHT@@
     response = llm.create_chat_completion(messages=messages, response_format=@3@, temperature=0.0, max_tokens=100)
     raw_reply = @@REPLY@@
     advice = parse_reply(raw_reply, sample_id)
     result = {'messages': messages, 'raw': raw_reply, 'used_fallback': advice is None,
               'final': {'sample_id': sample_id, 'advice': advice or '制定一周复习安排，先做一组基础练习。'}}
     (output / 'R06_report.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
     print(result)
     ''', (('将回复文本解析为 Python 对象', 'json.loads(text)'), ('核对回复中的样本编号', "parsed['sample_id'] == sample_id"), ('请求输出 JSON 对象的格式字典', "{'type': 'json_object'}"))),
]
R04_DATA = {
    'R01_重复_模拟.csv': csv('''
        school;studytime;G3
        GP;2;9
        GP;2;9
        MS;;10
        MS;;10
        GP;3;
        MS;2;0
        '''),
    'R02_学校_模拟.csv': csv('''
        school;G3
        GP;0
        GP;9
        GP;10
        GP;
        MS;11
        MS;20
        '''),
    'R05_漏报_模拟.csv': csv('''
        school;actual;pred
        GP;1;0
        GP;1;1
        GP;0;1
        MS;0;0
        MS;0;1
        '''),
    'R06_画像_模拟.json': {'sample_id': 'P04', 'studytime': 2},
}
