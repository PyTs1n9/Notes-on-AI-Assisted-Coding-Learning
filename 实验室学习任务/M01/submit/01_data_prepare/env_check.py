import os
import sys
import torch
import torchvision

base = os.path.dirname(os.path.abspath(__file__))
env_path = os.path.join(base, 'env.txt')

with open(env_path, 'w', encoding='utf-8') as file:
	file.write("Python版本: " + sys.version + '\n')
	file.write("解释器路径: " + sys.executable + '\n')
	file.write("PyTorch版本: " + torch.__version__ + '\n')
	file.write("torchvision版本: " + torchvision.__version__ + '\n')
	file.write("CUDA是否可用: " + str(torch.cuda.is_available()) + '\n')
