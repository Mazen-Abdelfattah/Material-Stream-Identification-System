import cv2
import numpy as np
import os
from pathlib import Path

dataPath = Path("dataset")
outputPath = Path("augmented_dataset")

#get imgs
typesDict = {
    'cardboard' : list(dataPath.glob('cardboard/*')),
    'glass' : list(dataPath.glob('glass/*')),
    'metal' : list(dataPath.glob('metal/*')),
    'paper' : list(dataPath.glob('paper/*')),
    'plastic' : list(dataPath.glob('plastic/*')),
    'trash' : list(dataPath.glob('trash/*')),
}


def rotate(img):
    angle=np.random.randint(-20,20)
    h,w =img.shape[:2]
    M = cv2.getRotationMatrix2D((w//2, h//2), angle, 1)
    return cv2.warpAffine(img, M, (w, h))

def flip(img):
    return cv2.flip(img,1)

def zoom(img):
    h, w = img.shape[:2]
    factor = 1.1
    zoomed = cv2.resize(img, None, fx=factor, fy=factor)
    return zoomed[:h, :w]

def noise(img):
    noise = np.random.randint(0, 20, img.shape, dtype='uint8')
    return cv2.add(img, noise)

def brightness(img):
    value = np.random.randint(-40, 40)
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    v = hsv[:, :, 2].astype(np.int16)
    v = np.clip(v + value, 0, 255)
    hsv[:, :, 2] = v.astype(np.uint8)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

def blur(img):
    k = np.random.choice([3, 5, 7])
    return cv2.GaussianBlur(img, (k, k), 0)

def color_jitter(img):
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    hsv[:,:,1] = np.clip(hsv[:,:,1] * np.random.uniform(0.6, 1.4), 0, 255)
    hsv[:,:,2] = np.clip(hsv[:,:,2] * np.random.uniform(0.6, 1.4), 0, 255)
    return cv2.cvtColor(hsv, cv2.COLOR_HSV2BGR)

def random_crop(img):
    h, w = img.shape[:2]
    crop_percent = np.random.uniform(0.85, 1.0)
    new_h = int(h * crop_percent)
    new_w = int(w * crop_percent)

    y1 = np.random.randint(0, h - new_h)
    x1 = np.random.randint(0, w - new_w)
    cropped = img[y1:y1+new_h, x1:x1+new_w]
    return cv2.resize(cropped, (w, h))

augmentaiontypes = [rotate,flip,zoom,noise,brightness,blur,color_jitter,random_crop]

for typeName, images in typesDict.items():
    outDir= outputPath / typeName
    outDir.mkdir(exist_ok=True)

    for img_path in images:
        img = cv2.imread(str(img_path))

        for i in range(len(augmentaiontypes)):
            augImg = img.copy()
            numAugs = np.random.randint(1, 4)
            for _ in range(numAugs):
                augmentationIdx =np.random.randint(0,len(augmentaiontypes))
                augImg = augmentaiontypes[augmentationIdx](augImg)
            saveName = f"{img_path.stem}_AUG{i}.jpg"
            cv2.imwrite(str(outDir / saveName), augImg)