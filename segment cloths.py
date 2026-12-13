import silence_tensorflow.auto
import os
import json
import datetime
import numpy as np
import pandas as pd
import skimage
import skimage.draw
from skimage.draw import polygon
import time
import cv2
import matplotlib.pyplot as plt
from mrcnn.config import Config
from mrcnn import utils
import mrcnn.model as modellib
from mrcnn import visualize
from mrcnn.model import log
from os import listdir
import tensorflow as tf
import random

import warnings
import skimage
import imageio
import glob
import imgaug
import multiprocessing
import seaborn as sns
from collections import Counter

from PIL import Image, ImageDraw
from tqdm import tqdm
from sklearn.model_selection import KFold, train_test_split
from PIL import Image, ImageEnhance
from mrcnn import visualize
import sys
from imgaug import augmenters as iaa

warnings.filterwarnings('ignore')
tqdm.pandas()

# print(f'Python Version: {sys.version}')
# print(f'Tensorflow Version: {tf.__version__}')
# print(f'Tensorflow Keras Version: {tf.keras.__version__}')



train_df = pd.read_csv('./DeepFashion2 Resized/input/train.csv')
validation_df = pd.read_csv('./DeepFashion2 Resized/input/validation.csv')

train_df['path'] = train_df['path'].str.replace('working', 'DeepFashion2 Resized')
validation_df['path'] = validation_df['path'].str.replace('working', 'DeepFashion2 Resized')


validation_df['segmentation'] = validation_df['segmentation'].progress_apply(lambda x: json.loads(x.replace("'", "\"")))
train_df['segmentation'] = train_df['segmentation'].progress_apply(lambda x: json.loads(x.replace("'", "\"")))

validation_df['b_box'] = validation_df['b_box'].progress_apply(lambda x: json.loads(x.replace("'", "\"")))
train_df['b_box'] = train_df['b_box'].progress_apply(lambda x: json.loads(x.replace("'", "\"")))


print(train_df.tail())
print("\n\n")
print(validation_df.tail())



def balanced_sampling(df, n_samples_per_category):
    sampled_images = set()

    sampled_df = pd.DataFrame()

    for category in df['category_name'].unique(): # loop iterates over each unique value
        category_images = set(df[df['category_name'] == category]['path'].unique())  # df[df['category_name'] == category] filters the DataFrame df to only include rows where the category_name matches the current category in the loop.

        available_images = category_images - sampled_images
        if len(available_images) < n_samples_per_category:
            selected_images = available_images
        else:
            selected_images = set(np.random.choice(list(available_images), size=n_samples_per_category, replace=False))  # np.random.choice() requires a sequence as input, hence we convert into list.

        sampled_images = sampled_images.union(selected_images)

        sampled_df = pd.concat([sampled_df, df[df['path'].isin(selected_images)]], axis=0) # isin checks the path in selected_iamges and adds only those images

    return sampled_df.sample(frac=1).reset_index(drop=True) 


train_df = balanced_sampling(train_df, 1300)  # 1320
validation_df = balanced_sampling(validation_df, 1500)  # 400

grouped_train = train_df.groupby('path') 
grouped_validation = validation_df.groupby('path')

agg_funcs = {
    'b_box': list,
    'category_name': list,
    'segmentation': list,
    'category_id': list,
    'img_height': 'first',
    'img_width': 'first'
}

train_df = grouped_train.agg(agg_funcs).reset_index()
validation_df = grouped_validation.agg(agg_funcs).reset_index()


print(train_df.tail())
print("\n\n")
print(validation_df.tail())
print("\n\n")



fig, axes = plt.subplots(1, 2, figsize=(15, 45), sharey=True)  

combinations_df_train = pd.DataFrame()
combinations_df_validation = pd.DataFrame()

combinations_df_train['category_name'] = train_df['category_name']
combinations_df_train['category_combination'] = combinations_df_train['category_name'].apply(lambda x: ', '.join(sorted(x)))
counter = Counter(combinations_df_train['category_combination']) 
combinations_df_train = combinations_df_train.join(pd.DataFrame(list(counter.items()), columns=['Category Combination', 'Count']))
sns.barplot(data=combinations_df_train, y='Category Combination', x='Count', ax=axes[0]).set_title('Category pair distribution in Training Set')

combinations_df_validation['category_name'] = validation_df['category_name']
combinations_df_validation['category_combination'] = combinations_df_validation['category_name'].apply(lambda x: ', '.join(sorted(x)))
counter = Counter(combinations_df_validation['category_combination'])
combinations_df_validation = combinations_df_validation.join(pd.DataFrame(list(counter.items()), columns=['Category Combination', 'Count']))
sns.barplot(data=combinations_df_validation, y='Category Combination', x='Count', ax=axes[1]).set_title('Category pair distribution in Validation Set')

# plt.show()


validation_df, test_df = train_test_split(validation_df, test_size=0.50, random_state=42)

fig, axes = plt.subplots(1, 3, figsize=(22, 10), sharey=True)

categories = [category for sublist in train_df['category_name'] for category in sublist]
counter = Counter(categories)
categories = pd.DataFrame(list(counter.items()), columns=['Category', 'Count'])
sns.barplot(data=categories, x='Category', y='Count', ax=axes[0], order=categories.sort_values('Count', ascending=False).Category).set_title('Category distribution in Training Set')
axes[0].tick_params('x', labelrotation=90)

categories = [category for sublist in validation_df['category_name'] for category in sublist]
counter = Counter(categories)
categories = pd.DataFrame(list(counter.items()), columns=['Category', 'Count'])
sns.barplot(data=categories, x='Category', y='Count', ax=axes[1], order=categories.sort_values('Count', ascending=False).Category).set_title('Category distribution in Validation Set')
axes[1].tick_params('x', labelrotation=90)

categories = [category for sublist in test_df['category_name'] for category in sublist]
counter = Counter(categories)
categories = pd.DataFrame(list(counter.items()), columns=['Category', 'Count'])
sns.barplot(data=categories, x='Category', y='Count', ax=axes[2], order=categories.sort_values('Count', ascending=False).Category).set_title('Category distribution in Test Set')
axes[2].tick_params('x', labelrotation=90)

plt.tight_layout()
# plt.show()



if len(validation_df) % 2 != 0:
    random_index = validation_df.sample(n=1).index
    validation_df = validation_df.drop(random_index)

if len(train_df) % 2 != 0:
    random_index = train_df.sample(n=1).index
    train_df = train_df.drop(random_index)

if len(test_df) % 2 != 0:
    random_index = test_df.sample(n=1).index
    test_df = test_df.drop(random_index)

# print(len(validation_df))
# print(len(train_df))
# print(len(test_df))


num_instances_train = train_df['category_id'].apply(len).tolist()
num_instances_validation = validation_df['category_id'].apply(len).tolist()
num_instances_test = test_df['category_id'].apply(len).tolist()

fig, axs = plt.subplots(1, 3, figsize=(20, 5), sharey=True, tight_layout=True)

sns.countplot(x=num_instances_train, ax=axs[0]).set_title('Training Dataset')
axs[0].set_xlabel('Number of Instances')

sns.countplot(x=num_instances_validation, ax=axs[1]).set_title('Validation Dataset')
axs[1].set_xlabel('Number of Instances')

sns.countplot(x=num_instances_test, ax=axs[2]).set_title('Test Dataset')
axs[2].set_xlabel('Number of Instances')

# plt.show()



HEIGHT_TARGET = 256
WIDTH_TARGET = 256
SHAPE_TARGET = (HEIGHT_TARGET, WIDTH_TARGET)


class ClothDataset(utils.Dataset):
    def __init__(self, df):
        super().__init__()
        self.df = df

    def load_dataset(self):
        categories = ["short sleeve top", "long sleeve top", "short sleeve outwear", "long sleeve outwear", "vest", "sling",
                      "shorts", "trousers", "skirt", "short sleeve dress", "long sleeve dress", "vest dress", "sling dress"]
        for index, category in enumerate(categories):
            self.add_class("fashion", index + 1, category.lower())

        for vertical_flip in [True, False]:
            for horizontal_flip in [True, False]:
                for index, row in self.df.iterrows():
                    self.add_image('fashion',
                                   image_id=index, path=row['path'], bounding_box=row['b_box'],
                                   segmentation=row['segmentation'], category_name=row['category_name'],
                                   category_id=row['category_id'], img_height=row['img_height'],
                                   img_width=row['img_width'], vertical_flip=vertical_flip,
                                   horizontal_flip=horizontal_flip)

    def extract_boxes(self, image_id):
        image_info = self.image_info[image_id]
        boxes = np.array(image_info['bounding_box'])
        category_names = image_info['category_name']
        return boxes, category_names, image_info['img_width'], image_info['img_height']

    def load_mask(self, image_id):
        info = self.image_info[image_id]
        img_width = info['img_width']
        img_height = info['img_height']
        mask_list = info['segmentation']

        masks = np.zeros([img_height, img_width, len(mask_list)], dtype='uint8')

        for i, masks_per_instance in enumerate(mask_list):
            full_mask = np.zeros([img_height, img_width], dtype='uint8')
            for seg_mask in masks_per_instance:
                rr, cc = polygon(seg_mask[1::2], seg_mask[0::2], (img_height, img_width))
                full_mask[rr, cc] = 1
            masks[:, :, i] = full_mask

        class_ids = np.array(info['category_id'], dtype='int32')
        return masks, class_ids

    def image_reference(self, image_id):
        info = self.image_info[image_id]
        return info['path']


dataset = ClothDataset(train_df)
dataset.load_dataset()
dataset.prepare()

plt.figure(figsize=(25, 80))
for i in range(5):
    ax = plt.subplot(1, 5, i+1)
    image_id = random.choice(dataset.image_ids)
    image = dataset.load_image(image_id)
    mask, class_ids = dataset.load_mask(image_id)
    bbox = utils.extract_bboxes(mask)
    print(dataset.image_reference(image_id))
    visualize.display_instances(image, bbox, mask, class_ids, dataset.class_names, ax=ax)

plt.tight_layout()
# plt.show()


DATASET_LENGTH = len(train_df)
MAX_BATCH = 2
BATCH_SIZE = sorted([int(DATASET_LENGTH / n) for n in range(1, DATASET_LENGTH + 1) if DATASET_LENGTH % n == 0 and DATASET_LENGTH / n <= MAX_BATCH], reverse=True)[0]

STEPS = int(DATASET_LENGTH / BATCH_SIZE)
print(STEPS)


VAL_DATASET_LENGTH = len(validation_df)
MAX_BATCH = 2
VAL_BATCH_SIZE = sorted([int(VAL_DATASET_LENGTH / n) for n in range(1, VAL_DATASET_LENGTH + 1) if VAL_DATASET_LENGTH % n == 0 and VAL_DATASET_LENGTH / n <= MAX_BATCH], reverse=True)[0]
VAL_STEPS = int(VAL_DATASET_LENGTH / VAL_BATCH_SIZE)
print(VAL_STEPS)


class ClothConfig(Config):
    NAME = "fashion_config"

    GPU_COUNT = 1
    IMAGES_PER_GPU = 2
    STEPS_PER_EPOCH = STEPS
    VALIDATION_STEPS = VAL_STEPS

    NUM_CLASSES = 1 + 13

    IMAGE_MIN_DIM = HEIGHT_TARGET
    IMAGE_MAX_DIM = WIDTH_TARGET
    IMAGE_SHAPE = [HEIGHT_TARGET, WIDTH_TARGET, 3]
    IMAGE_RESIZE_MODE = 'square'
    BACKBONE = 'efficientnetv2-b0'

    TRAIN_BN = False

    LEARNING_RATE = 0.0001
    WEIGHT_DECAY = 0.0
    LR_SCHEDULE = False

    MAX_QUEUE_SIZE = 3

    CACHE = False

    DEBUG = False

    WORKERS = 0

    LOSS_WEIGHTS = {
        'rpn_class_loss': 1.0,
        'rpn_bbox_loss': 1.0,
        'mrcnn_class_loss': 1.0,
        'mrcnn_bbox_loss': 1.0,
        'mrcnn_mask_loss': 1.0,
    }

    FPN_CLASSIF_FC_LAYERS_SIZE = 1024
    RPN_ANCHOR_SCALES = (16, 32, 64, 128, 256)

    PRE_NMS_LIMIT = 1500

    POST_NMS_ROIS_TRAINING = 800
    POST_NMS_ROIS_INFERENCE = 800

    MAX_GT_INSTANCES = 2
    TRAIN_ROIS_PER_IMAGE = 200
    DETECTION_MAX_INSTANCES = 3

    RPN_NMS_THRESHOLD = 0.70
    DETECTION_MIN_CONFIDENCE = 0.50
    DETECTION_NMS_THRESHOLD = 0.30
    ROI_POSITIVE_RATIO = 0.33

    MASK_SHAPE = (28, 28)

    USE_MINI_MASK = True
    MINI_MASK_SHAPE = (56, 56)


config = ClothConfig()
print(config.display())


training_data = ClothDataset(train_df)
training_data.load_dataset()
training_data.prepare()

validation_data = ClothDataset(validation_df)
validation_data.load_dataset()
validation_data.prepare()

config = ClothConfig()



CHECKPOINT_DIRECTORY = './model_checkpoints_head'
os.makedirs(CHECKPOINT_DIRECTORY)
model = modellib.MaskRCNN(mode='training', model_dir=CHECKPOINT_DIRECTORY, config=config)  # initializes a Mask R-CNN model in training mode, specifying the directory for checkpoints (CHECKPOINT_DIRECTORY) and applying a custom configuration (config)

COCO_MODEL_PATH = './mask_rcnn_coco.h5'
model.load_weights(COCO_MODEL_PATH, by_name=True, exclude=["mrcnn_class_logits", "mrcnn_bbox_fc", "mrcnn_bbox", "mrcnn_mask",

model.keras_model.layers[1].load_weights('./Instance_Segmentation/efficientnetv2_model_checkpoints/efficientnetv2-b0-imagenet21k.h5')

print(model.show_summary())

augmentation = iaa.Sequential([
   iaa.Fliplr(0.5)
])


start_train = time.time()
model.train(train_dataset=training_data, val_dataset=validation_data, learning_rate=0.0002, layers='heads', epochs=3,
            augmentation=None)

end_train = time.time()
minutes = round((end_train - start_train) / 60, 2)
print(f'Training took {minutes} minutes')

history = model.keras_model.history.history


start_train = time.time()
model.train(train_dataset=training_data, val_dataset=validation_data, learning_rate=0.0001, layers='all', epochs=9,
            augmentation=augmentation)
end_train = time.time()
minutes = round((end_train - start_train) / 60, 2)
print(f'Training all took {minutes} minutes')

new_history = model.keras_model.history.history
for k in new_history:
    history[k] = history[k] + new_history[k]


start_train = time.time()
model.train(train_dataset=training_data, val_dataset=validation_data, learning_rate=0.00002, layers='all', epochs=3,
            augmentation=augmentation)
end_train = time.time()
minutes = round((end_train - start_train) / 60, 2)
print(f'Training all took {minutes} minutes')

new_history = model.keras_model.history.history
for k in new_history:
    history[k] = history[k] + new_history[k]

np.save('./history_efficientNetv2-S.npy', history)



history = np.load("./history_efficientNetv2-S.npy", allow_pickle=True).item()


def plot_history_metric(ax, metric, f_best=np.argmax):  # f_best: A function to determine the "best" epoch based on the metric, such as np.argmax for finding the highest accuracy
    values = history[metric]
    N_EPOCHS = len(values)
    if N_EPOCHS <= 20:
        x = np.arange(1, N_EPOCHS + 1)
    else:
        x = [1, 5] + [10 + 5 * idx for idx in range((N_EPOCHS - 10) // 5 + 1)]

    x_ticks = np.arange(1, N_EPOCHS + 1)

    ax.plot(x_ticks, values, label='train')
    argmin = f_best(values)
    ax.scatter(argmin + 1, values[argmin], color='red', s=75, marker='o', label='train_best')
    ax.set_ylabel(metric, fontsize=15, labelpad=10)
    ax.set_xlabel('epoch', fontsize=15, labelpad=10)
    ax.tick_params(axis='x', labelsize=12)
    ax.tick_params(axis='y', labelsize=12)
    ax.set_xticks(x)
    ax.legend(prop={'size': 15})


best_epoch = np.argmin(history["val_loss"]) + 1
print("Best epoch: ", best_epoch)
print("Valid loss: ", history["val_loss"][best_epoch - 1])


fig, axs = plt.subplots(2, 3, figsize=(22, 18))
plot_history_metric(axs[0, 0], 'loss', f_best=np.argmin)
plot_history_metric(axs[0, 1], 'rpn_class_loss', f_best=np.argmin)
plot_history_metric(axs[0, 2], 'rpn_bbox_loss', f_best=np.argmin)
plot_history_metric(axs[1, 0], 'mrcnn_class_loss', f_best=np.argmin)
plot_history_metric(axs[1, 1], 'mrcnn_bbox_loss', f_best=np.argmin)
plot_history_metric(axs[1, 2], 'mrcnn_mask_loss', f_best=np.argmin)

plot_history_metric(axs[0, 0], 'val_loss', f_best=np.argmin)
plot_history_metric(axs[0, 1], 'val_rpn_class_loss', f_best=np.argmin)
plot_history_metric(axs[0, 2], 'val_rpn_bbox_loss', f_best=np.argmin)
plot_history_metric(axs[1, 0], 'val_mrcnn_class_loss', f_best=np.argmin)
plot_history_metric(axs[1, 1], 'val_mrcnn_bbox_loss', f_best=np.argmin)
plot_history_metric(axs[1, 2], 'val_mrcnn_mask_loss', f_best=np.argmin)

axs[0, 0].legend(['loss', 'val_loss'])
axs[0, 0].grid()


axs[0, 1].legend(['rpn_class_loss', 'val_rpn_class_loss '])
axs[0, 1].grid()

axs[0, 2].legend(['rpn_bbox_loss', 'val_rpn_bbox_loss'])
axs[0, 2].grid()

axs[1, 0].legend(['mrcnn_class_loss', 'val_mrcnn_class_loss'])
axs[1, 0].grid()

axs[1, 1].legend(['mrcnn_bbox_loss', 'val_mrcnn_bbox_loss'])
axs[1, 1].grid()

axs[1, 2].legend(['mrcnn_mask_loss', 'val_mrcnn_mask_loss'])
axs[1, 2].grid()


fig.tight_layout()
fig.show()



glob_list = glob.glob(f'./model_checkpoints_head/fashion*/mask_rcnn_fashion_config_{best_epoch:04d}.h5')
model_path = glob_list[0] if glob_list else ''
print(model_path)

model_path = "/kaggle/input/efficientnetv2b0-training/mask_rcnn_fashion_config_0012.h5"

DATASET_LENGTH = len(test_df)
MAX_BATCH = 2
BATCH_SIZE = sorted([int(DATASET_LENGTH / n) for n in range(1, DATASET_LENGTH + 1) if DATASET_LENGTH % n == 0 and DATASET_LENGTH / n <= MAX_BATCH], reverse=True)[0]
STEPS = int(DATASET_LENGTH/BATCH_SIZE)
print(STEPS)



class InferenceConfig(ClothConfig):
    IMAGES_PER_GPU = 1
    DETECTION_MAX_INSTANCES = 1
    DETECTION_MIN_CONFIDENCE = 0.50
    USE_MINI_MASK = False
    STEPS_PER_EPOCH = STEPS

inference_config = InferenceConfig()
inference_config.display()


model = modellib.MaskRCNN(mode="inference", config=inference_config, model_dir='./')

if 'efficientnetv2-' in inference_config.BACKBONE:
    model.keras_model.layers[1].layers[-1].trainable = False

assert model_path != '', "Provide path to trained weights"
print("\nLoading weights from ", model_path)
model.load_weights(model_path, by_name=True)


testing_data = ClothDataset(test_df)
testing_data.load_dataset()
testing_data.prepare()


label_names = ["short sleeve top", "long sleeve top", "short sleeve outwear", "long sleeve outwear", "vest", "sling",
               "shorts", "trousers", "skirt", "short sleeve dress", "long sleeve dress", "vest dress", "sling dress"]
fig, axs = plt.subplots(figsize=(22, 8))
for i in range(10):
    ax = plt.subplot(2, 5, i + 1)
    image_path = test_df.sample()['path'].values[0]

    img = cv2.imread(image_path)
    img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)

    result = model.detect([img])
    r = result[0]

    if r['masks'].size > 0:
        masks = np.zeros((img.shape[0], img.shape[1], r['masks'].shape[-1]), dtype=np.uint8) # if the mask is 3D the .shape[-1] will give the channels and if its 2D then its the width. (last index)
        for m in range(r['masks'].shape[-1]):
            masks[:, :, m] = cv2.resize(r['masks'][:, :, m].astype('uint8'),
                                        (img.shape[1], img.shape[0]), interpolation=cv2.INTER_NEAREST)

        y_scale = img.shape[0] / 256
        x_scale = img.shape[1] / 256
        rois = (r['rois'] * [y_scale, x_scale, y_scale, x_scale]).astype(int)
    else:
        masks, rois = r['masks'], r['rois']

    visualize.display_instances(img, rois, masks, r['class_ids'], ['bg'] + label_names, r['scores'], title=image_id, ax=ax)

plt.tight_layout()
plt.show()


def plot_actual_vs_predicted(dataset, model, config, n_images):
    image_ids = np.random.choice(dataset.image_ids, n_images)
    fig, axs = plt.subplots(figsize=(30, 15))
    for i, image_id in enumerate(image_ids):
        image, image_meta, gt_class_id, gt_bbox, gt_mask = \
            modellib.load_image_gt(dataset, config, image_id)
        info = dataset.image_info[image_id]
        print("image ID: {}.{} ({}) {}".format(info["source"], info["id"], image_id,
                                               dataset.image_reference(image_id)))
        print("Original image shape: ",
              modellib.parse_image_meta(image_meta[np.newaxis, ...])["original_image_shape"][0])

        molded_images = np.expand_dims(modellib.mold_image(image, inference_config), 0)

        results = model.detect([image], verbose=0)

        r = results[0]
        log("gt_class_id", gt_class_id)
        log("gt_bbox", gt_bbox)
        log("gt_mask", gt_mask)

        utils.compute_ap_range(gt_bbox, gt_class_id, gt_mask,
                               r['rois'], r['class_ids'], r['scores'], r['masks'],
                               verbose=1)

        ax = plt.subplot(2, 5, i + 1)
        visualize.display_differences(
            image,
            gt_bbox, gt_class_id, gt_mask,
            r['rois'], r['class_ids'], r['scores'], r['masks'],
            dataset.class_names,
            show_box=False, show_mask=False, ax=ax,
            iou_threshold=0.5, score_threshold=0.5)

plot_actual_vs_predicted(testing_data, model, inference_config, 10)


all_scores = []
all_class_ids = []
actual_labels = []
predicted_labels = []

def calculate_mAP(data_loader, threshold=0.5):
    APs = []

    for image_id in tqdm(data_loader.image_ids):
        image, image_meta, gt_class_id, gt_bbox, gt_mask = \
            modellib.load_image_gt(data_loader, inference_config,
                                   image_id)
        molded_images = np.expand_dims(modellib.mold_image(image, inference_config), 0)

        results = model.detect([image], verbose=0)
        r = results[0]

        AP, precisions, recalls, overlaps = utils.compute_ap(gt_bbox, gt_class_id, gt_mask,
                                                             r["rois"], r["class_ids"], r["scores"], r['masks'],
                                                             iou_threshold=threshold)

        APs.append(AP)
        all_scores.extend(r["scores"])
        all_class_ids.extend(r["class_ids"])
        actual_labels.extend(gt_class_id)
        predicted_labels.extend(r["class_ids"])

    print("mAP@IoU{:.2f}: {:.2f}".format(threshold, np.mean(APs)))

calculate_mAP(testing_data)
calculate_mAP(testing_data, 0.65)
calculate_mAP(testing_data, 0.75)
calculate_mAP(testing_data, 0.85)
calculate_mAP(testing_data, 0.95)

calculate_mAP(testing_data)
print(all_scores)
print(all_class_ids)


fig, axs = plt.subplots(figsize=(15, 8))
plt.hist(all_scores, bins=50, facecolor='blue', alpha=0.7)
plt.title('Histogram of Confidence Scores Across All Garment Categories')
plt.xlabel('Score')
plt.ylabel('Number of Predictions')
plt.show()


boxprops = dict(linestyle='-', linewidth=4, color='b')
medianprops = dict(linestyle='-', linewidth=4, color='r')

df = pd.DataFrame({
    'Scores': all_scores,
    'Class': all_class_ids
})

df.boxplot(column='Scores', by='Class', showmeans=True,
           whiskerprops=dict(linestyle='-', linewidth=1.5),
           capprops=dict(linestyle='-', linewidth=1.5),
           boxprops=boxprops,
           medianprops=medianprops,
           figsize=(20, 12))
# dict(linestyle='-', linewidth=1.5)
plt.title('Box Plot of Confidence Scores by Class Across All Images')
plt.suptitle('')
plt.xticks(range(1, 14), labels=["short sleeve top", "long sleeve top", "short sleeve outwear", "long sleeve outwear", "vest", "sling",
                 "shorts", "trousers", "skirt", "short sleeve dress", "long sleeve dress", "vest dress", "sling dress"], rotation=45)
plt.xlabel('Class ID')
plt.ylabel('Score')
plt.show()


all_scores = []
all_class_ids = []
actual_labels = []
predicted_labels = []


def calculate_mAP_conf(data_loader, threshold=0.5):
    APs = []

    for image_id in tqdm(data_loader.image_ids):
        image, image_meta, gt_class_id, gt_bbox, gt_mask = \
            modellib.load_image_gt(data_loader, inference_config,
                                   image_id)
        molded_images = np.expand_dims(modellib.mold_image(image, inference_config), 0)

        results = model.detect([image], verbose=0)
        r = results[0]

        AP, precisions, recalls, overlaps = utils.compute_ap(gt_bbox, gt_class_id, gt_mask,
                                                             r["rois"], r["class_ids"], r["scores"], r['masks'],
                                                             iou_threshold=threshold)

        APs.append(AP)
        if len(r["class_ids"]) == 1 and r["class_ids"][0] != 0:
            all_scores.append(r["scores"][0])
            all_class_ids.append(r["class_ids"][0])
            actual_labels.extend(gt_class_id)
            predicted_labels.append(r["class_ids"][0])

    print("mAP@IoU{:.2f}: {:.2f}".format(threshold, np.mean(APs)))

def filter_single_garment_rows(df):
    """Filter rows of a DataFrame that have only one garment."""
    return df[df['category_name'].apply(lambda x: len(x) == 1)]  # if the string has only one character then it will return that row


filtered_df = filter_single_garment_rows(test_df)
filtered_data = ClothDataset(filtered_df)
filtered_data.load_dataset()
filtered_data.prepare()

calculate_mAP_conf(filtered_data)


def plot_confidence_matrix(actual_labels, predicted_labels, all_scores, class_names):
    n_classes = len(class_names)

    confidence_matrix = np.zeros((n_classes, n_classes))
    count_matrix = np.zeros((n_classes, n_classes))

    for i in range(len(predicted_labels)):
        confidence_matrix[actual_labels[i], predicted_labels[i]] += all_scores[i]
        count_matrix[actual_labels[i], predicted_labels[i]] += 1

    confidence_matrix = np.divide(confidence_matrix, count_matrix, out=np.zeros_like(confidence_matrix),
                                  where=count_matrix != 0)

    mask = np.ones_like(confidence_matrix, dtype=bool)
    mask[confidence_matrix.argmax(axis=0), np.arange(n_classes)] = False
    # confidence_matrix.argmax(axis=0)
    # np.arange(n_classes)
    # mask[confidence_matrix.argmax(axis=0), np.arange(n_classes)] = False

    plt.figure(figsize=(20, 12))
    ax = sns.heatmap(confidence_matrix, annot=True, cmap="Reds", cbar=False, mask=mask,
                     xticklabels=class_names, yticklabels=class_names)
    sns.heatmap(confidence_matrix, annot=True, cmap="Blues", cbar=False, mask=~mask, vmin=0.52,
                xticklabels=class_names, yticklabels=class_names, ax=ax)
    plt.xlabel('Actual labels')
    plt.ylabel('Predicted labels')
    plt.show()


plot_confidence_matrix(actual_labels, predicted_labels, all_scores, ["background", "short sleeve top", "long sleeve top", "short sleeve outwear", "long sleeve outwear", "vest", "sling",
                 "shorts", "trousers", "skirt", "short sleeve dress", "long sleeve dress", "vest dress", "sling dress"])


def filter_by_category_name(df, category):
    """Filter rows of a DataFrame where 'category_name' column contains only the specified category."""
    return df[df['category_name'].apply(lambda x: x == [category])]


for category in ["short sleeve top", "long sleeve top", "short sleeve outwear", "long sleeve outwear", "vest", "sling",
                 "shorts", "trousers", "skirt", "short sleeve dress", "long sleeve dress", "vest dress", "sling dress"]:
    filtered_df = filter_by_category_name(test_df, category)
    filtered_data = ClothDataset(filtered_df)
    filtered_data.load_dataset()
    filtered_data.prepare()
    print("\n\nEvaluation for images with only " + category)
    calculate_mAP(filtered_data)
    calculate_mAP(filtered_data, 0.60)
    calculate_mAP(filtered_data, 0.75)


def filter_by_category_name(df, category):
    """Filter rows of a DataFrame where 'category_name' column contains the specified category."""
    return df[df['category_name'].apply(lambda x: category in x)]

for category in ["short sleeve top", "long sleeve top", "short sleeve outwear", "long sleeve outwear", "vest", "sling",
                 "shorts", "trousers", "skirt", "short sleeve dress", "long sleeve dress", "vest dress", "sling dress"]:
    filtered_df = filter_by_category_name(test_df, category)
    filtered_data = ClothDataset(filtered_df)
    filtered_data.load_dataset()
    filtered_data.prepare()
    print("\n\nEvaluation for images with atleast one " + category)
    calculate_mAP(filtered_data)
    calculate_mAP(filtered_data, 0.60)
    calculate_mAP(filtered_data, 0.75)

