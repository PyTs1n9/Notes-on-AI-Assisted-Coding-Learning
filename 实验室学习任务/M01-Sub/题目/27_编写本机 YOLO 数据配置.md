# 27 编写本机 YOLO 数据配置

03 深度学习 · 食堂备餐与餐盘回收

## 练习目标

根目录、分区路径和检测类别映射。

## 给定材料

第 26 题的核查结果、`../M01/exam/vision/detection/`。

## 任务

以检测数据的绝对路径为根，配置 `train`、`val`、`test` 指向相对图像目录。`names` 的 0 是 `leftover`、1 是 `utensil`。保存后在本机回读并核对文件夹存在。

## 交付

`work/03_dl/det.yaml`，键为 `path,train,val,test,names`。

## 验收点

从任意当前目录回读，三个实际图像目录都能定位，train/val 可找到并配对其标签。

## 卡住时再看

可查 `os.path.abspath`、`yaml.safe_dump`、`yaml.safe_load`。 建议约 20–40 行核心代码。导入、路径和输出排版不计。

## 我的作答 / 疑问

[返回题目索引](索引.md)
