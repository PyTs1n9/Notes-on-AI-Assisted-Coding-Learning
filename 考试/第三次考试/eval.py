import torch

flowers_class_path = r'D:\Code\Python\人工智能基础\考试\第三次考试\flowers_class.pth'
model = torch.load(flowers_class_path, weights_only=True)

