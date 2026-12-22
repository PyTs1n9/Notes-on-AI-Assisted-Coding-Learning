# OpenCV操作以及运行时间

- 使用getRotationMatrix2D和warpAffine完成旋转，旋转30度，不进行缩放
- 使用resize进行缩放，等比放大1.2倍
- 使用flip进行垂直翻转
- 对图片进行像素切片，分别对宽高进行首尾10%的切割
- 使用convertScaleAbs将图片alpha值调亮1.2
- OpenCV运行时间为：0.0186

# torchvision操作以及运行时间

- 使用rotate宣传30度
- 使用resize放大1.2倍
- 使用hflip垂直翻转
- 使用center_crop切割80%
- 使用adjust_brightness将饱和度提升1.2
- torchvision运行时间为：0.0203