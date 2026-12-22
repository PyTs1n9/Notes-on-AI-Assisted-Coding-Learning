import sys
import pandas as pd
import numpy as np
import sklearn
import matplotlib as plt
import cv2
import torch
import torchvision
import ultralytics
import PIL
import yaml
import tqdm

pkgs = {
	"python": sys,
	"pandas": pd,
	"numpy": np,
	"sklearn": sklearn,
	"matplotlib": plt,
	"cv2": cv2,
	"torch": torch,
	"torchvision": torchvision,
	"ultralytics": ultralytics,
	"PIL": PIL,
	"yaml": yaml,
	"tqdm": tqdm
}

with open('env_check.txt', 'w', encoding='utf-8') as f:
	f.write(f"python: {sys.version}\n")
	for name, mod in pkgs.items():
		if name == "python":
			continue
		f.write(f"{name}: {mod.__version__}\n")
