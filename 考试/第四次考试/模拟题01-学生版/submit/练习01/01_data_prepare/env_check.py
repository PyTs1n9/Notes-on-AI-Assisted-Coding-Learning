import sys
import numpy
import pandas
import sklearn
import matplotlib
import cv2
import torch
import torchvision
import ultralytics
import PIL
import yaml
import tqdm

with open('env_check.txt', 'w', encoding='utf-8') as f:
	f.write(f'Python: {sys.version}' + '\n')
	f.write(f'NumPy: {numpy.__version__}' + '\n')
	f.write(f'Pandas: {pandas.__version__}' + '\n')
	f.write(f'scikit-learn: {sklearn.__version__}' + '\n')
	f.write(f'Matplotlib: {matplotlib.__version__}' + '\n')
	f.write(f'OpenCV: {cv2.__version__}' + '\n')
	f.write(f'PyTorch: {torch.__version__}' + '\n')
	f.write(f'torchvision: {torchvision.__version__}' + '\n')
	f.write(f'Ultralytics: {ultralytics.__version__}' + '\n')
	f.write(f'Pillow: {PIL.__version__}' + '\n')
	f.write(f'PyYAML: {yaml.__version__}' + '\n')
	f.write(f'tqdm: {tqdm.__version__}' + '\n')

