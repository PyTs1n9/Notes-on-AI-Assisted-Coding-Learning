# 31 回放 JSON 并汇总

04 智能应用 · 食堂备餐与餐盘回收

## 练习目标

顺序不打乱、按结果计数。

## 给定材料

`../M01/exam/replay/events.json`、`materials/events_extra.json`，以及第 30 题的函数。

## 任务

按原顺序读回放列表，逐条给出 `id,status,confidence,decision`。汇总各决策的条数。文件路径做成可替换，保持同样格式即可运行。

## 交付

`work/04_app/replay_records.csv`、`replay_summary.json`；JSON 可直接用决策名作为键。

## 验收点

主输入 12 条。CSV 顺序与 JSON 一致，汇总之和等于处理数。换用补充回放文件后处理数与新输入一致。

## 卡住时再看

可查 `json.load`、`csv.DictWriter`、`Counter`。 建议约 20–40 行核心代码。导入、路径和输出排版不计。

## 我的作答 / 疑问

[返回题目索引](索引.md)
