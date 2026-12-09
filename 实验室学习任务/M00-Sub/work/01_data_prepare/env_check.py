import sys
from pathlib import Path
import torch
import torchvision

base = Path(__file__).resolve().parent
input_path = base / "env.txt"

with open(input_path,'w',encoding='utf-8') as file:
	file.write("torchvision版本：" + torchvision.__version__ + '\n')
	file.write("torch版本：" + torch.__version__ + '\n')
	file.write("python版本：" + sys.version + '\n')
	file.write("解释器版本：" + sys.executable + '\n')
	file.write("cuda是否可用：" + str(torch.cuda.is_available()) + '\n')
