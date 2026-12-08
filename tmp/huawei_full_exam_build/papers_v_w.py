from paper_core import Task, csv, ml_setup

V05 = [
Task('定位同时缺失的字段', '原始 CSV、`V01_同行_模拟.csv`',
     '按列统计两字段的缺失数，分别核对：只缺学习档位、只缺缺勤、两项都缺。第四类是两项均完整，由框架计算。',
     '`V01_patterns.csv`，每张表一行，包含四类互斥计数。', '把并集拆成互斥三类，实际有同行双空。', '''
     import pandas as pd

     @@PATHS@@
     @@RAW@@
     check = pd.read_csv(data / 'V01_同行_模拟.csv', sep=';')
     rows = []
     for name, frame in [('raw', raw), ('check', check)]:
         a = frame['studytime'].isna()
         b = frame['absences'].isna()
         only_study = @1@
         only_absences = @2@
         both = @3@
         rows.append((name, int(only_study.sum()), int(only_absences.sum()), int(both.sum()), int((~a & ~b).sum())))
         print(name, 'missing_per_field=', {'studytime': int(a.sum()), 'absences': int(b.sum())})
     result = pd.DataFrame(rows, columns=['source', 'only_study', 'only_absences', 'both', 'neither'])
     result.to_csv(output / 'V01_patterns.csv', index=False)
     print(result.to_string(index=False))
     ''', (('只缺 studytime 的逐行条件', 'a & ~b'), ('只缺 absences 的逐行条件', '~a & b'), ('两列都缺的逐行条件', 'a & b'))),
Task('缺勤清洗前后的缺勤段迁移', '原始 CSV、`V02_迁移_模拟.csv`',
     '先删缺失 `G3`，框架已用剩余行均值填补缺勤。取替换前整列中位数，替换严格超过 30 的记录。分别统计清洗前后缺勤不低于 10 次的人数，再数从不低于 10 降至低于 10 的记录。两种计数都基于填补完成的记录。',
     '`V02_transitions.csv`，两份数据各一行，含替换前、后人数及跨段下降人数。', '区分被替换与跨过 10 次边界，核验 30 留在高段、31 可能降到低段。', '''
     import pandas as pd

     @@PATHS@@
     @@RAW@@
     check = pd.read_csv(data / 'V02_迁移_模拟.csv', sep=';')
     rows = []
     for name, frame in [('raw', raw), ('check', check)]:
         before = frame.loc[frame['G3'].notna(), 'absences'].astype(float)
         before = before.fillna(before.mean())
         median = @1@
         after = before.mask(@2@, median)
         dropped = @3@
         rows.append((name, int(before.ge(10).sum()), int(after.ge(10).sum()), int(dropped.sum())))
     result = pd.DataFrame(rows, columns=['source', 'before_count', 'after_count', 'crossed_down'])
     result.to_csv(output / 'V02_transitions.csv', index=False)
     print(result.to_string(index=False))
     ''', (('填补后、替换前缺勤中位数', 'before.median()'), ('需要替换的异常缺勤位置', 'before.gt(30)'), ('填补后不低于 10、替换完低于 10 的逐行条件', 'before.ge(10) & after.lt(10)'))),
Task('训练中位数填补未知样本', '原始 CSV、`V03_预测输入_模拟.csv`',
     '只用正式训练特征学习每列中位数，用所得参数填补新的输入。核验样例中的极端值不能参与学习。查看学习到的中位数和填补后的数据。',
     '`V03_filled.csv` 和 `V03_train_medians.json`。', '把考点从整表清洗变为已拟合参数的复用，样例中位数不同。', '''
     import json
     import pandas as pd
     from sklearn.impute import SimpleImputer
     from sklearn.model_selection import train_test_split

     @@PATHS@@
     @@RAW@@
     features = ['studytime', 'absences']
     X_train, _ = train_test_split(raw[features], test_size=0.25,
                                   stratify=raw['G3'].lt(10), random_state=53)
     imputer = SimpleImputer(strategy=@1@)
     imputer.fit(@2@)
     check = pd.read_csv(data / 'V03_预测输入_模拟.csv', sep=';')
     filled = @3@
     result = pd.DataFrame(filled, columns=features)
     result.insert(0, 'case_id', check['case_id'])
     learned = dict(zip(features, imputer.statistics_.tolist()))
     result.to_csv(output / 'V03_filled.csv', index=False)
     (output / 'V03_train_medians.json').write_text(json.dumps(learned, indent=2), encoding='utf-8')
     print(learned, result.to_string(index=False))
     ''', (('按列用中位数填补的策略值', "'median'"), ('学习填补参数的数据', 'X_train'), ('用已经拟合的对象转换样例特征', 'imputer.transform(check[features])'))),
Task('比较均衡权重对漏报的影响', '原始 CSV',
     '只改变逻辑回归的类别权重，其他条件一致。测试集分别计算默认权重和均衡权重的正类精确率、召回率和漏报数。从结果中观察少报和错报的取舍。',
     '`V04_weights.csv`，两种权重各一行。', '固定模型、切分和决策方法，只改变训练权重，分别观察两种指标。', ml_setup(57) + '''
from sklearn.metrics import precision_score, recall_score

@@PATHS@@
rows = []
for weight in (None, 'balanced'):
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000, class_weight=@1@))
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    precision = @2@
    recall = recall_score(y_test, pred, zero_division=0)
    missed = @3@
    rows.append((weight or 'none', precision, recall, int(missed.sum())))
result = pd.DataFrame(rows, columns=['weight', 'precision', 'recall', 'false_negative'])
result.to_csv(output / 'V04_weights.csv', index=False)
print(result.to_string(index=False))
''', (('本轮要使用的权重参数', 'weight'), ('在测试集算正类精确率', 'precision_score(y_test, pred, zero_division=0)'), ('实际高风险且预测低风险的逐行条件', 'y_test.eq(1) & (pred == 0)'))),
Task('导出最接近阈值的漏报错例', '原始 CSV、`V05_错例_模拟.csv`',
     '从真实测试集和模拟概率表分别筛出漏报。固定阈值 0.50，达到阈值即判高风险。只对漏报算距阈值差，距离最近的优先，并列按匿名编号升序，取前两条。',
     '`V05_test_errors.csv`、`V05_check_errors.csv`，含匿名编号、真实标签、概率和差值。', '候选从高概率个体变为真实正类且阈值下方的错例。', ml_setup(65) + '''
@@PATHS@@
model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(X_train, y_train)
probability = model.predict_proba(X_test)[:, 1]
scored = pd.DataFrame({'sample_id': [f'U{i:03}' for i in X_test.index],
                       'actual': y_test.to_numpy(), 'probability': probability})
check = pd.read_csv(data / 'V05_错例_模拟.csv', sep=';')
for name, frame in [('test', scored), ('check', check)]:
    missed = @1@
    errors = frame.loc[missed].copy()
    errors['gap'] = @2@
    top = @3@
    top.to_csv(output / f'V05_{name}_errors.csv', index=False)
    print(name, top.to_string(index=False))
''', (('真实正类且未达到预警阈值的行', "frame['actual'].eq(1) & frame['probability'].lt(0.50)"), ('当前漏报概率与阈值的距离', "0.50 - errors['probability']"), ('按差值、编号升序取前两条', "errors.sort_values(['gap', 'sample_id']).head(2)"))),
Task('复用本地模型，逐人独立生成', '本机 Qwen2 GGUF、`V06_批量画像_模拟.json`',
     '只加载一次模型，为两条匿名画像分别调用一次聊天。每条画像使用独立消息列表。按输入顺序将编号、实际消息和助手回复对应保存。',
     '`V06_batch.json`，一人一条记录，每条各有自己的用户消息。', '一份模型重复使用，两条请求之间不拼接聊天历史。', '''
     import json

     @@PATHS@@
     @@LLM@@
     profiles = json.loads((data / 'V06_批量画像_模拟.json').read_text(encoding='utf-8'))
     llm = @@WEIGHT@@
     records = []
     for profile in profiles:
         sample_id = @1@
         prompt = f"样本 {sample_id} 学习时间档位 {profile['studytime']}，曾挂科 {profile['failures']} 次。给一句中文学习建议。"
         messages = @2@
         response = @@CHAT@@
         reply = @3@
         records.append({'sample_id': sample_id, 'messages': messages, 'reply': reply})
     (output / 'V06_batch.json').write_text(json.dumps(records, ensure_ascii=False, indent=2), encoding='utf-8')
     print(records)
     ''', (('读取当前画像自己的编号', "profile['sample_id']"), ('为当前画像新建只有一条用户消息的列表', "[{'role': 'user', 'content': prompt}]"), ('提取当前调用返回的第一条助手回复', "response['choices'][0]['message']['content']"))),
]
V05_DATA = {
    'V01_同行_模拟.csv': csv('''
        school;studytime;absences
        GP;;4
        MS;2;
        GP;;
        MS;2;5
        GP;3;9
        '''),
    'V02_迁移_模拟.csv': csv('''
        case_id;absences;G3
        A;1;9
        B;2;0
        C;4;10
        D;30;15
        E;31;12
        F;3;10
        G;500;
        '''),
    'V03_预测输入_模拟.csv': csv('''
        case_id;studytime;absences
        G1;;9
        G2;4;
        G3;4;60
        '''),
    'V05_错例_模拟.csv': csv('''
        sample_id;actual;probability
        X05;1;0.49
        X02;1;0.49
        X06;1;0.50
        X01;0;0.499
        X03;1;0.41
        '''),
    'V06_批量画像_模拟.json': [
        {'sample_id': 'P05A', 'studytime': 1, 'failures': 2},
        {'sample_id': 'P05B', 'studytime': 3, 'failures': 0},
    ],
}

W06 = [
Task('核验分数段边界与空段', '原始 CSV、`W01_分段_模拟.csv`',
     '同一逻辑处理两张表。先转数值并筛选 0–20 整数，再统计指定的四个闭区间。没有样本的分段也要输出 0，核对四段合计。',
     '`W01_counts.csv`（两份数据各四段）和 `grade_distribution.png`（原表四段柱图，绘图框架已给）。', '样例含紧邻的 5 和 6、有效边界与空段，防止开闭区间和遗漏空段。', '''
     import pandas as pd
     import matplotlib.pyplot as plt

     @@PATHS@@
     @@RAW@@
     check = pd.read_csv(data / 'W01_分段_模拟.csv', sep=';')
     rows = []
     for name, frame in [('raw', raw), ('check', check)]:
         score = @1@
         valid = score.loc[@2@]
         intervals = [(0, 5), (6, 10), (11, 15), (16, 20)]
         counts = []
         for low, high in intervals:
             count = @3@
             counts.append(count)
             rows.append((name, f'{low}--{high}', count))
         print(name, 'valid=', len(valid), 'sum=', sum(counts))
     result = pd.DataFrame(rows, columns=['source', 'band', 'count'])
     result.to_csv(output / 'W01_counts.csv', index=False)
     raw_bins = result.loc[result['source'].eq('raw')]
     fig, ax = plt.subplots()
     ax.bar(raw_bins['band'], raw_bins['count'])
     ax.set(title='Final Grade Distribution', xlabel='Score Range', ylabel='Student Count', ylim=(0, None))
     fig.tight_layout()
     fig.savefig(output / 'grade_distribution.png', dpi=150)
     plt.close(fig)
     print(result.to_string(index=False))
     ''', (('把成绩转成数值，无效文字转为空值', "pd.to_numeric(frame['G3'], errors='coerce')"), ('保留 0 到 20 的整数位置', 'score.between(0, 20) & score.mod(1).eq(0)'), ('当前闭区间内有效成绩条数', 'int(valid.between(low, high).sum())'))),
Task('同时核对清洗前分母与标签分母', '原始 CSV、`W02_标签_模拟.csv`',
     '先保留 G3 非缺失行，再增加标签。计算高风险人数、保留行占原表的比例、清洗后高风险率。比例用 0–1 小数，样例中原表与清洗后分母不同。',
     '`W02_labels.csv`，两张表各一行。', '同一张统计表并列两个分母，检验删行后标签比例是否用对人数。', '''
     import pandas as pd

     @@PATHS@@
     @@RAW@@
     check = pd.read_csv(data / 'W02_标签_模拟.csv', sep=';')
     rows = []
     for name, frame in [('raw', raw), ('check', check)]:
         kept = frame.dropna(subset=['G3']).copy()
         kept['risk_label'] = @1@
         high = int(kept['risk_label'].sum())
         retained = @2@
         risk_rate = @3@
         rows.append((name, len(frame), len(kept), high, retained, risk_rate))
     result = pd.DataFrame(rows, columns=['source', 'raw_rows', 'kept_rows', 'high', 'retention', 'risk_rate'])
     result.to_csv(output / 'W02_labels.csv', index=False)
     print(result.to_string(index=False))
     ''', (('小于 10 标为 1，其他保留行标为 0', "kept['G3'].lt(10).astype(int)"), ('保留人数占清洗前人数的比例', 'len(kept) / len(frame)'), ('高风险人数占保留人数的比例', 'high / len(kept)'))),
Task('筛查会泄漏标签的候选特征', '原始 CSV',
     '比赛练习模拟在第一次测验成绩出炉前预警。删除当时不可用的 `G1、G2、G3`，也排除目标列 `risk_label`。保留其余候选的原顺序。用指定标签分层划出测试集。',
     '`W03_manifest.json`，记录保留特征及测试人数、测试正类人数。', '候选表故意混入后测成绩与标签，在切分前明确可用时间点。', '''
     import json
     import pandas as pd
     from sklearn.model_selection import train_test_split

     @@PATHS@@
     @@RAW@@
     raw['risk_label'] = raw['G3'].lt(10).astype(int)
     candidates = ['studytime', 'G1', 'failures', 'G3', 'age', 'G2', 'traveltime', 'risk_label']
     forbidden = @1@
     allowed = @2@
     X = raw[allowed]
     y = raw['risk_label']
     X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=84, stratify=@3@)
     result = {'features': X_train.columns.tolist(), 'test_rows': len(X_test), 'test_high': int(y_test.sum())}
     (output / 'W03_manifest.json').write_text(json.dumps(result, indent=2), encoding='utf-8')
     print(result)
     ''', (('列出全部不能当作输入的候选字段', "{'G1', 'G2', 'G3', 'risk_label'}"), ('排除这些字段并保持候选原顺序', '[name for name in candidates if name not in forbidden]'), ('划分时用于分层的标签', 'y'))),
Task('按验证集 AP 选双模型', '原始 CSV',
     '已给定分层训练、验证、测试集。备选为逻辑回归和 LightGBM。比较验证集正类概率的 AP（平均精确率），较高者入选，并列按模型名升序。只对入选模型计算测试 AP，不重新拟合。',
     '`W04_valid_scores.csv` 和 `W04_selected.json`。', '模型选择依据从测试集固定类别指标改为验证集概率指标，给最终测试留出独立数据。', '''
     import json
     import pandas as pd
     from lightgbm import LGBMClassifier
     from sklearn.linear_model import LogisticRegression
     from sklearn.metrics import average_precision_score
     from sklearn.model_selection import train_test_split
     from sklearn.pipeline import make_pipeline
     from sklearn.preprocessing import StandardScaler

     @@PATHS@@
     @@RAW@@
     @@FEATURES@@
     X_dev, X_test, y_dev, y_test = train_test_split(X, y, stratify=y, test_size=0.20, random_state=85)
     X_train, X_valid, y_train, y_valid = train_test_split(X_dev, y_dev, stratify=y_dev, test_size=0.25, random_state=86)
     models = {'LR': make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)),
               'LightGBM': LGBMClassifier(n_estimators=35, num_leaves=7, n_jobs=1, verbosity=-1)}
     rows = []
     for name, model in models.items():
         model.fit(X_train, y_train)
         proba = @1@
         rows.append((name, average_precision_score(y_valid, proba)))
     scores = pd.DataFrame(rows, columns=['model', 'valid_ap'])
     winner = @2@
     best = models[winner]
     prediction = @3@
     report = {'winner': winner, 'n_test': len(y_test), 'test_ap': average_precision_score(y_test, prediction)}
     scores.to_csv(output / 'W04_valid_scores.csv', index=False)
     (output / 'W04_selected.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
     print(scores.to_string(index=False), '\\n' + str(report))
     ''', (('当前模型对验证集给出的正类概率', 'model.predict_proba(X_valid)[:, 1]'), ('取验证 AP 最大的模型名，并列按模型名升序', "scores.sort_values(['valid_ap', 'model'], ascending=[False, True]).iloc[0]['model']"), ('入选模型对测试集的正类概率', 'best.predict_proba(X_test)[:, 1]'))),
Task('验证集冻结阈值并生成风险画像', '原始 CSV',
     '仅在验证集比较给定三档阈值。选择正类 F2（更重视召回）最高的阈值，并列取较高阈值。将该阈值原样用在测试集，导出概率最高的三条预警画像，并列按匿名编号升序。画像只包含匿名编号、学习档位、历史挂科、概率和阈值。',
     '`W05_policy.csv` 和 `W05_profiles.csv`。', '用 F2 选阈值并冻结，在测试集落盘匿名画像。', '''
     import pandas as pd
     from sklearn.linear_model import LogisticRegression
     from sklearn.metrics import fbeta_score
     from sklearn.model_selection import train_test_split
     from sklearn.pipeline import make_pipeline
     from sklearn.preprocessing import StandardScaler

     @@PATHS@@
     @@RAW@@
     @@FEATURES@@
     X_dev, X_test, y_dev, _ = train_test_split(X, y, stratify=y, test_size=0.20, random_state=88)
     X_train, X_valid, y_train, y_valid = train_test_split(X_dev, y_dev, stratify=y_dev, test_size=0.25, random_state=89)
     model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000)).fit(X_train, y_train)
     p = model.predict_proba(X_valid)[:, 1]
     rows = []
     for threshold in (0.30, 0.40, 0.50):
         flag = p >= threshold
         rows.append((threshold, @1@))
     trials = pd.DataFrame(rows, columns=['threshold', 'valid_f2'])
     frozen = @2@
     p_test = model.predict_proba(X_test)[:, 1]
     profiles = X_test[['studytime', 'failures']].copy()
     profiles.insert(0, 'sample_id', [f'U{i:03}' for i in X_test.index])
     profiles = profiles.assign(probability=p_test, threshold=frozen)
     top = profiles.loc[@3@].sort_values(['probability', 'sample_id'], ascending=[False, True]).head(3)
     trials.to_csv(output / 'W05_policy.csv', index=False)
     top.to_csv(output / 'W05_profiles.csv', index=False)
     print('threshold=', frozen, '\\n' + top.to_string(index=False))
     ''', (('算验证集正类 F2，零分母时按 0', 'fbeta_score(y_valid, flag, beta=2, zero_division=0)'), ('按 F2、阈值降序取第一档', "float(trials.sort_values(['valid_f2', 'threshold'], ascending=False).iloc[0]['threshold'])"), ('按已冻结阈值标记测试集预警位置', 'p_test >= frozen'))),
Task('把可信数值写入离线报告', '本机 Qwen2 GGUF、`W06_预警画像_模拟.json`',
     '用供给的概率和阈值判断是否预警。将匿名画像和预警标记作为输入，请本地模型只生成一条建议。报告中的匿名编号、概率、阈值和预警标记直接从程序和输入取得。保存助手原文，去掉首尾空白后为空则填预设建议。',
     '`W06_report.json`，包含原始消息、回复和最终报告，数值可回查对应画像。', '真实数值从结构化输入回填，只将建议一栏交给模型生成。', '''
     import json

     @@PATHS@@
     @@LLM@@
     profile = json.loads((data / 'W06_预警画像_模拟.json').read_text(encoding='utf-8'))
     alert = @1@
     details = dict(profile, alert=alert)
     messages = [{'role': 'user', 'content': '根据以下匿名画像写一句中文学习建议，只输出建议。\\n' + @2@}]
     llm = @@WEIGHT@@
     response = @@CHAT@@
     reply = @@REPLY@@
     advice = @3@
     final = {'sample_id': profile['sample_id'], 'probability': profile['probability'],
              'threshold': profile['threshold'], 'alert': alert, 'advice': advice}
     result = {'messages': messages, 'raw_reply': reply, 'final': final}
     (output / 'W06_report.json').write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding='utf-8')
     print(result)
     ''', (('概率达到阈值时标为预警，含等于', "profile['probability'] >= profile['threshold']"), ('把含预警标记的画像序列化为 JSON 文本', 'json.dumps(details, ensure_ascii=False)'), ('优先取去掉首尾空白的回复，空则用预设建议', "reply.strip() or '本周复习两类易错题并记录订正过程。'"))),
]
W06_DATA = {
    'W01_分段_模拟.csv': csv('''
        case_id;G3
        A;0
        B;5
        C;6
        D;20
        E;
        F;11.2
        G;缺考
        H;22
        '''),
    'W02_标签_模拟.csv': csv('''
        case_id;G3
        A;0
        B;9
        C;10
        D;19
        E;
        F;
        '''),
    'W06_预警画像_模拟.json': {'sample_id': 'P06', 'studytime': 2, 'failures': 1, 'probability': 0.40, 'threshold': 0.40},
}
