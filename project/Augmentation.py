import cv2
import numpy as np
# import os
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


# Count original images
print("Original Dataset Sizes:")
print("-" * 40)
for name, images in typesDict.items():
    print(f"{name:12} : {len(images):4} images")
print("-" * 40)


# Find the target size (we'll balance to the largest class)
max_size = max(len(images) for images in typesDict.values())
TARGET_SIZE = max_size * 8  # Target: 8x the largest class

print(f"\nTarget size per class: {TARGET_SIZE} images")
print("(After augmentation all classes will be balanced)")
print("-" * 40)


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



def perspective_transform(img):
    """New: Random perspective transformation"""
    h, w = img.shape[:2]
    offset = int(h * 0.1)
    
    src_points = np.float32([[0, 0], [w, 0], [0, h], [w, h]])
    dst_points = np.float32([
        [np.random.randint(0, offset), np.random.randint(0, offset)],
        [w - np.random.randint(0, offset), np.random.randint(0, offset)],
        [np.random.randint(0, offset), h - np.random.randint(0, offset)],
        [w - np.random.randint(0, offset), h - np.random.randint(0, offset)]
    ])
    
    M = cv2.getPerspectiveTransform(src_points, dst_points)
    return cv2.warpPerspective(img, M, (w, h))


def sharpen(img):
    kernel = np.array([[-1, -1, -1],
                       [-1,  9, -1],
                       [-1, -1, -1]])
    return cv2.filter2D(img, -1, kernel)



augmentation_types = [
    rotate, flip, zoom, noise, brightness, 
    blur, color_jitter, random_crop,
    perspective_transform, sharpen
]


# Process each class
print("\nAugmenting dataset...")
print("=" * 60)


for typeName, images in typesDict.items():
    outDir= outputPath / typeName
    outDir.mkdir(parents=True, exist_ok=True)
    
    original_count = len(images)
    
    # Calculate how many augmentations per image we need
    augs_per_image = TARGET_SIZE // original_count

    print(f"\n{typeName.upper()}:")
    print(f"  Original images: {original_count}")
    print(f"  Augmentations per image: {augs_per_image}")

    total_generated = 0

    for img_path in images:
        img = cv2.imread(str(img_path))
        if img is None:
            continue
        
        for i in range(augs_per_image):
            augImg = img.copy()
            num_augs = np.random.randint(1, 5)
            for _ in range(num_augs):
                aug_func = np.random.choice(augmentation_types)
                augImg = aug_func(augImg)
            
            # Save augmented image
            saveName = f"{img_path.stem}_AUG{i:03d}.jpg"
            cv2.imwrite(str(outDir / saveName), augImg)
            total_generated += 1
    print(f"  Total generated: {total_generated}")


print("\n" + "=" * 60)
print("Augmentation complete!")
print("\nFinal Dataset Sizes:")
print("-" * 40)

for typeName in typesDict.keys():
    augmented_images = list((outputPath / typeName).glob('*.jpg'))
    print(f"{typeName:12} : {len(augmented_images):5} images")

print("-" * 40)
print("\nAll classes are now balanced!")