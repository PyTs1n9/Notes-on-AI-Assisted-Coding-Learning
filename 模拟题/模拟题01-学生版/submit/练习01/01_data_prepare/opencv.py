import cv2
import numpy as np
import pandas as pd
from pathlib import Path
IMG=Path(r'D:\download\模拟题01-学生版\模拟题01-学生版\练习资源\图像增强样本')
DGS=Path(r'D:\download\模拟题01-学生版\模拟题01-学生版\submit\练习01\01_data_prepare\augmented\opencv')
all_img=sorted([f for f in Path(IMG).rglob('*') if f.suffix.lower() in ['.jpg','.png']])[:5]
def imread_cv2(x):
    buf=np.fromfile(str(x),dtype=np.uint8)
    img=cv2.imdecode(buf,cv2.IMREAD_COLOR)
    return img
def imwrite_cv2(file_path,img):
    suffix=Path(file_path).suffix
    ok,buf=cv2.imencode(suffix,img)
    if ok:
        buf.tofile(str(file_path))
    return ok
def aug_flip(img):
    return cv2.flip(img,flipCode=1)
def aug_rotate(img,angle):
    h,w=img.shape[:2]
    center=(w/2,h/2)
    M=cv2.getRotationMatrix2D(center,angle,1.0)
    return cv2.warpAffine(img,M,(w,h),borderMode=cv2.BORDER_REFLECT)
def aug_color(img,alpha=1.3,beta=30):
    return cv2.convertScaleAbs(img,alpha=alpha,beta=beta)
def aug_rsize(img,target_h=200,target_w=200):
    return cv2.resize(img,(target_h,target_w),interpolation=cv2.INTER_AREA)
def aug_center_crop(img):
    h,w=img.shape[:2]
    side=min(h,w)
    x_start=(w-side)//2
    y_start=(h-side)//2
    return img[y_start:y_start+side,x_start:x_start+side]

DGS.parent.mkdir(parents=True,exist_ok=True)
for img_path in all_img:
    rel=img_path.relative_to(IMG)
    out_dir=DGS/rel.parent
    out_dir.mkdir(parents=True,exist_ok=True)

    img=imread_cv2(str(img_path))

    imwrite_cv2(str(out_dir/f'{img_path.stem}_flip{img_path.suffix}'),aug_flip(img))
    imwrite_cv2(str(out_dir/f'{img_path.stem}_rot{img_path.suffix}'),aug_rotate(img,angle=15))
    imwrite_cv2(str(out_dir/f'{img_path.stem}_color{img_path.suffix}'),aug_color(img))
    imwrite_cv2(str(out_dir/f'{img_path.stem}_crop{img_path.suffix}'),aug_center_crop(img))
    imwrite_cv2(str(out_dir/f'{img_path.stem}_resize{img_path.suffix}'),aug_rsize(img))