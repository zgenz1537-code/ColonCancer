if True:
    from reset_random import reset_random

    reset_random()
import glob
import os
import time

import cmapy
import cv2
import numpy as np
import tqdm
from keras import models
from keras.applications.imagenet_utils import preprocess_input
from keras_cv_attention_models.coatnet import CoAtNet0
from keras_preprocessing.image import img_to_array, load_img

from utils import CLASSES

SHAPE = (224, 224, 3)


def get_image_to_predict(im_path):
    img = load_img(im_path, target_size=SHAPE)
    x = img_to_array(img)
    x = np.expand_dims(x, axis=0)
    return preprocess_input(x)


def get_feature(img, model):
    feature = model.predict(img, verbose=False)
    feature = feature.flatten()
    return feature.tolist()


if __name__ == "__main__":
    DATA_DIR = "Data/preprocessed"
    SAVE_DIR = "Data/features"
    m = CoAtNet0(input_shape=(224, 224, 3), pretrained="imagenet")
    backbone_output = m.layers[-2].output
    m = models.Model(inputs=m.input, outputs=backbone_output)
    features = []
    labels = []
    for cls in CLASSES:
        sd = os.path.join(SAVE_DIR, cls)
        os.makedirs(sd, exist_ok=True)
        images_list = sorted(glob.glob(os.path.join(DATA_DIR, cls, "*")))
        for img_path in tqdm.tqdm(
            images_list,
            desc="[INFO] Extracting Features For Class :: {0}".format(cls),
        ):
            im_name = os.path.basename(img_path)
            im_save_path = os.path.join(sd, im_name)
            im = get_image_to_predict(img_path)
            fe = get_feature(im, m)
            fm = cv2.imread(img_path)
            fm = cv2.applyColorMap(fm, cmapy.cmap("tab10"))
            cv2.imwrite(im_save_path, fm)
            features.append(fe)
            labels.append(CLASSES.index(cls))
        time.sleep(0.1)
    features = np.array(features, ndmin=2)
    print("[INFO] Features Shape :: {0}".format(features.shape))
    print("[INFO] Saving Features and Labels")
    f_path = os.path.join(SAVE_DIR, "features.npy")
    np.save(f_path, features)
    labels = np.array(labels)
    l_path = os.path.join(SAVE_DIR, "labels.npy")
    np.save(l_path, labels)
