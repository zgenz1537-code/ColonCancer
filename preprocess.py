import glob
import os

import cv2
import tqdm

from utils import CLASSES


def guided_filter(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    filtered_image = cv2.ximgproc.guidedFilter(
        guide=gray, src=img, radius=8, eps=0.01, dDepth=-1
    )
    return filtered_image


def dynamic_histogram_equalization(img):
    lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
    l_, a, b = cv2.split(lab)
    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    l_equalized = clahe.apply(l_)
    equalized_lab = cv2.merge((l_equalized, a, b))
    img = cv2.cvtColor(equalized_lab, cv2.COLOR_LAB2BGR)
    return img


def preprocess(path):
    img = cv2.imread(path)
    filtered = guided_filter(img)
    equalized = dynamic_histogram_equalization(filtered)
    return {
        "Source": img,
        "Guided Filtered": filtered,
        "Dynamic Histogram Equalized": equalized,
    }


if __name__ == "__main__":
    DATA_DIR = "Data/source"
    SAVE_DIR = "Data/preprocessed"
    for c in CLASSES:
        images_list = sorted(glob.glob(os.path.join(DATA_DIR, c, "*")))
        save_dir = os.path.join(SAVE_DIR, c)
        os.makedirs(save_dir, exist_ok=True)
        for img_path in tqdm.tqdm(
            images_list, desc="[INFO] Preprocessing Images From => {0} :".format(c)
        ):
            s_path = os.path.join(save_dir, os.path.basename(img_path))
            pp = preprocess(img_path)
            cv2.imwrite(s_path, pp["Dynamic Histogram Equalized"])
