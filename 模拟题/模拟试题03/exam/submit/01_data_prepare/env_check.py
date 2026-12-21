import sys, pandas, numpy, sklearn, cv2, torch, torchvision, ultralytics, PIL, yaml, tqdm

with open("env_check.txt", 'w', encoding='utf-8') as f:
	f.write("Python: " + sys.version + '\n')
	f.write("Pandas: " + pandas.__version__ + '\n')
	f.write("NumPy: " + numpy.__version__ + '\n')
	f.write("scikit-learn: " + sklearn.__version__ + '\n')
	f.write("OpenCV: " + cv2.__version__ + '\n')
	f.write("PyTorch: " + torch.__version__ + '\n')
	f.write("torchvision: " + torchvision.__version__ + '\n')
	f.write("Ultralytics: " + ultralytics.__version__ + '\n')
	f.write("Pillow: " + PIL.__version__ + '\n')
	f.write("PyYAML: " + yaml.__version__ + '\n')
	f.write("tqdm: " + tqdm.__version__ + '\n')
