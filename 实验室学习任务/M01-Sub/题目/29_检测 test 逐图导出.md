# 29 检测 test 逐图导出

03 深度学习 · 食堂备餐与餐盘回收

## 练习目标

保存带框图、允许零检出。

## 给定材料

第 28 题的 `det_best.pt` 及 `../M01/exam/vision/detection/images/test/`。

## 任务

按文件名对所有 test 图推理。每张图保存结果图，以及 `image` 和 `detections`。每个检出项记录 `class_id`、`class_name`、`confidence` 和像素 `xyxy`。无检出使用空列表并照样保存图。固定置信度阈值为 0.25。

## 交付

`work/03_dl/det_predictions.json` 和 `det_rendered/`。

## 验收点

test 图、JSON 记录和结果图逐一对应。每框类号在规定范围，置信度在 0～1。无检出的图也有条目和结果图。

## 卡住时再看

可查 `YOLO.predict`、结果对象的 `boxes` 与 `plot`。 建议约 20–40 行核心代码。导入、路径和输出排版不计。

## 我的作答 / 疑问

[返回题目索引](索引.md)
