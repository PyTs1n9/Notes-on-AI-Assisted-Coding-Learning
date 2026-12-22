# 图像增强记录

输入：`D:\Code\Python\人工智能基础\模拟题\模拟题01-学生版\练习资源\图像增强样本` 中按文件名排序的前 5 张图片（img_001.jpg, img_002.jpg, img_003.jpg, img_004.jpg, img_005.jpg）。

每张图分别旋转 30°、放大至 1.2 倍、水平翻转、中心裁切为宽高的 80%、亮度调整为 1.2 倍。
OpenCV 和 torchvision 各输出 25 张图片。

## 实际运行时间

计时包含图片读取、增强和保存，不含 Python 启动时间。

- OpenCV：0.0380 秒
- torchvision：0.0350 秒

复现：在本目录运行 `python augment_img.py`。
