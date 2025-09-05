import tensorflow as tf
import numpy as np
import os
import xml.etree.ElementTree as ET
import matplotlib.pyplot as plt
from tensorflow.keras import layers, Model, optimizers
from tensorflow.keras.optimizers.schedules import  CosineDecayRestarts
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from tensorflow.keras.utils import Sequence
import time

# 配置GPU内存增长
gpus = tf.config.list_physical_devices('GPU')
if gpus:
    try:
        for gpu in gpus:
            tf.config.experimental.set_memory_growth(gpu, True)
        logical_gpus = tf.config.list_logical_devices('GPU')
        print(f"{len(gpus)} 物理GPU, {len(logical_gpus)} 逻辑GPU")
    except RuntimeError as e:
        print(e)

# 配置超参数
IMAGE_SIZE = (320, 320)
BATCH_SIZE = 8
EPOCHS = 50
LEARNING_RATE = 1e-4
WARMUP_EPOCHS = 3
MOMENTUM = 0.937
NUM_CLASSES = 20

# 改进锚框配置：更适合大目标的锚框
ANCHORS = [
    [[19, 23], [35, 54], [89, 54]],
    [[55, 108], [130, 100], [90, 169]],
    [[243, 114], [162, 203], [269, 213]],
]
STRIDES = [8, 16, 32]

ANCHORS = [[[5, 7],  [8, 15],  [17, 12]],
           [[15, 31],  [31, 23],  [30, 60]],
           [[58, 45],  [58, 99],  [187, 163]]]

# VOC2007类别
VOC_CLASSES = [
    'aeroplane', 'bicycle', 'bird', 'boat', 'bottle',
    'bus', 'car', 'cat', 'chair', 'cow',
    'diningtable', 'dog', 'horse', 'motorbike', 'person',
    'pottedplant', 'sheep', 'sofa', 'train', 'tvmonitor'
]

# 数据集路径
VOC_ROOT = './VOCdevkit/VOC2007'
TRAIN_ANNOTATIONS = os.path.join(VOC_ROOT, 'Annotations')
TRAIN_IMAGES = os.path.join(VOC_ROOT, 'JPEGImages')
TRAIN_TXT = os.path.join(VOC_ROOT, 'ImageSets', 'Main', 'train.txt')
TEST_TXT = os.path.join(VOC_ROOT, 'ImageSets', 'Main', 'test.txt')


# VOC数据集加载器
class VOCDataset(Sequence):
    def __init__(self, image_ids, img_dir, ann_dir, image_size, batch_size, anchors, strides, shuffle=True,
                 training=True):
        self.image_ids = image_ids
        self.img_dir = img_dir
        self.ann_dir = ann_dir
        self.image_size = image_size
        self.batch_size = batch_size
        self.anchors = anchors
        self.strides = strides
        self.shuffle = shuffle
        self.training = training
        self.class_mapping = {cls: i for i, cls in enumerate(VOC_CLASSES)}
        self.on_epoch_end()

    def __len__(self):
        return int(np.ceil(len(self.image_ids) / self.batch_size))

    def __getitem__(self, index):
        indices = self.indices[index * self.batch_size: (index + 1) * self.batch_size]
        image_ids_batch = [self.image_ids[i] for i in indices]

        X, y = self.__data_generation(image_ids_batch)
        return X, y

    def on_epoch_end(self):
        self.indices = np.arange(len(self.image_ids))
        if self.shuffle:
            np.random.shuffle(self.indices)

    def parse_annotation(self, ann_path):
        tree = ET.parse(ann_path)
        root = tree.getroot()
        boxes = []
        classes = []
        for obj in root.iter('object'):
            cls_name = obj.find('name').text.lower().strip()
            if cls_name not in self.class_mapping:
                continue
            cls_id = self.class_mapping[cls_name]
            bbox = obj.find('bndbox')
            xmin = int(bbox.find('xmin').text)
            ymin = int(bbox.find('ymin').text)
            xmax = int(bbox.find('xmax').text)
            ymax = int(bbox.find('ymax').text)
            boxes.append([xmin, ymin, xmax, ymax])
            classes.append(cls_id)
        return np.array(boxes, dtype=np.float32), np.array(classes, dtype=np.int32)

    def __preprocess_image(self, img_path):
        img = load_img(img_path)
        img_array = img_to_array(img)
        original_h, original_w = img_array.shape[:2]
        target_h, target_w = self.image_size

        # 计算缩放比例
        scale = min(target_w / original_w, target_h / original_h)
        new_w = int(original_w * scale)
        new_h = int(original_h * scale)

        # 缩放图像
        img_resized = tf.image.resize(img_array, (new_h, new_w))
        # 获取调整后的实际尺寸
        actual_h = tf.shape(img_resized)[0]
        actual_w = tf.shape(img_resized)[1]

        # 新增Mosaic数据增强 (概率30%)
        if self.training and np.random.rand() < 0.3:
            # 随机选择3张额外图像进行Mosaic增强
            mosaic_imgs = [img_resized]
            mosaic_scales = [scale]
            mosaic_original_shapes = [(original_h, original_w)]

            # 从数据集随机选择3张图像
            for _ in range(3):
                if len(self.image_ids) == 0:
                    break
                rand_idx = np.random.randint(0, len(self.image_ids))
                rand_img_id = self.image_ids[rand_idx]
                rand_img_path = os.path.join(self.img_dir, f"{rand_img_id}.jpg")

                # 加载并预处理随机图像
                rand_img = load_img(rand_img_path)
                rand_img_array = img_to_array(rand_img)
                rand_original_h, rand_original_w = rand_img_array.shape[:2]
                rand_scale = min(target_w / rand_original_w, target_h / rand_original_h)
                rand_new_w = int(rand_original_w * rand_scale)
                rand_new_h = int(rand_original_h * rand_scale)
                rand_img_resized = tf.image.resize(rand_img_array, (rand_new_h, rand_new_w))

                mosaic_imgs.append(rand_img_resized)
                mosaic_scales.append(rand_scale)
                mosaic_original_shapes.append((rand_original_h, rand_original_w))

            # 创建Mosaic图像
            if len(mosaic_imgs) == 4:
                # 随机生成拼接中心点
                center_x = np.random.randint(target_w // 4, target_w * 3 // 4)
                center_y = np.random.randint(target_h // 4, target_h * 3 // 4)

                # 创建空白画布
                mosaic = np.zeros((self.image_size[0], self.image_size[1], 3), dtype=np.uint8)

                for i, img in enumerate(mosaic_imgs):
                    h, w = tf.shape(img)[0], tf.shape(img)[1]

                    # 根据图像索引确定位置
                    if i == 0:  # 左上角
                        x1, y1 = max(0, center_x - w), max(0, center_y - h)
                        x2, y2 = center_x, center_y
                        img_x1, img_y1 = w - (x2 - x1), h - (y2 - y1)
                        img_x2, img_y2 = w, h
                    elif i == 1:  # 右上角
                        x1, y1 = center_x, max(0, center_y - h)
                        x2, y2 = min(target_w, center_x + w), center_y
                        img_x1, img_y1 = 0, h - (y2 - y1)
                        img_x2, img_y2 = x2 - x1, h
                    elif i == 2:  # 左下角
                        x1, y1 = max(0, center_x - w), center_y
                        x2, y2 = center_x, min(target_h, center_y + h)
                        img_x1, img_y1 = w - (x2 - x1), 0
                        img_x2, img_y2 = w, y2 - y1
                    else:  # 右下角
                        x1, y1 = center_x, center_y
                        x2, y2 = min(target_w, center_x + w), min(target_h, center_y + h)
                        img_x1, img_y1 = 0, 0
                        img_x2, img_y2 = x2 - x1, y2 - y1

                    # 防止越界
                    if img_x1 >= img_x2 or img_y1 >= img_y2 or x1 >= x2 or y1 >= y2:
                        continue

                    # 放置图像到Mosaic画布
                    mosaic[y1:y2, x1:x2] = img[img_y1:img_y2, img_x1:img_x2]

                img_resized = mosaic

        if self.training:
            # 改进的数据增强策略，增加对大目标的处理
            if np.random.rand() < 0.5:
                img_resized = tf.image.random_flip_left_right(img_resized)
            if np.random.rand() < 0.3:
                img_resized = tf.image.random_brightness(img_resized, max_delta=0.2)
            if np.random.rand() < 0.3:
                img_resized = tf.image.random_contrast(img_resized, lower=0.7, upper=1.3)
            # 移除错误的旋转代码，该代码无法实现小角度旋转且可能导致尺寸问题
            if np.random.rand() < 0.2 and self.training:
                # 添加随机裁剪，特别关注包含大目标的区域
                # 基于实际图像尺寸动态计算裁剪尺寸，使用1/3比例降低裁剪失败风险
                crop_h = tf.maximum(10, actual_h // 3)
                crop_w = tf.maximum(10, actual_w // 3)
                # 确保裁剪尺寸不超过图像实际大小
                crop_h = tf.minimum(crop_h, actual_h)
                # 确保裁剪宽度不超过图像实际宽度
                crop_w = tf.minimum(crop_w, actual_w)
                img_resized = tf.image.random_crop(img_resized, size=[crop_h, crop_w, 3])
                # 确保裁剪后重新调整回正确的尺寸
                img_resized = tf.image.resize(img_resized, (new_h, new_w))

        # 直接缩放到目标尺寸
        img_resized = tf.image.resize(img_resized, (target_h, target_w))

        # 归一化到[0, 1]范围
        img_normalized = img_resized / 255.0
        return img_normalized, (original_h, original_w), scale

    def __convert_boxes(self, boxes, original_shape, scale):

        converted_boxes = []
        for box in boxes:
            xmin, ymin, xmax, ymax = box
            if xmin >= xmax or ymin >= ymax:
                continue
            # 缩放边界框
            xmin_new = xmin * scale
            ymin_new = ymin * scale
            xmax_new = xmax * scale
            ymax_new = ymax * scale

            # 转换为中心坐标和宽高
            cx = (xmin_new + xmax_new) / 2
            cy = (ymin_new + ymax_new) / 2
            bw = xmax_new - xmin_new
            bh = ymax_new - ymin_new
            if bw < 1 or bh < 1:
                continue

            converted_boxes.append([cx, cy, bw, bh])
        return np.array(converted_boxes, dtype=np.float32)

    def __create_yolo_targets(self, boxes, classes):
        num_layers = len(self.anchors)
        target_shapes = [(self.image_size[0] // s, self.image_size[1] // s) for s in self.strides]
        batch_size = len(boxes)
        targets = [
            np.zeros((batch_size, target_shapes[i][0], target_shapes[i][1], len(self.anchors[i]), 5 + NUM_CLASSES),
                     dtype=np.float32)
            for i in range(num_layers)
        ]

        # 改进的锚框匹配策略：为大目标提供更多正样本
        for batch_idx in range(len(boxes)):
            if len(boxes[batch_idx]) == 0:
                continue
            for box_idx in range(len(boxes[batch_idx])):
                box = boxes[batch_idx][box_idx]
                cls = classes[batch_idx][box_idx]
                cx, cy, bw, bh = box
                box_wh = np.array([bw, bh])

                # 判断目标大小（大、中、小）
                box_area = bw * bh
                is_large_object = box_area > 5000  # 根据数据集调整阈值

                # 改进1: 为大目标降低IOU阈值以获得更多正样本
                iou_threshold = 0.4 if is_large_object else 0.5

                # 改进2: 优先将大目标分配到低层级（大感受野）
                best_iou = 0
                best_layer = 0
                best_anchor = 0

                for layer_idx in range(num_layers):
                    anchors = np.array(self.anchors[layer_idx])
                    ious = self.__calculate_iou(box, anchors)

                    # 对于大目标，考虑更多可能的锚框
                    if is_large_object and layer_idx == 2:  # 最低层（大感受野）
                        positive_anchors = np.where(ious > iou_threshold)[0]
                        if len(positive_anchors) > 0:
                            # 对大目标可以允许多个正样本
                            for anchor_idx in positive_anchors:
                                # 直接设置目标，不追求最佳匹配
                                stride = self.strides[layer_idx]
                                grid_size = target_shapes[layer_idx]
                                anchor = anchors[anchor_idx]
                                grid_x = int(cx // stride)
                                grid_y = int(cy // stride)

                                if grid_x >= grid_size[1] or grid_y >= grid_size[0]:
                                    continue

                                tx = (cx / stride) - grid_x
                                ty = (cy / stride) - grid_y
                                epsilon = 1e-8
                                tw = np.log(bw / (anchor[0] + epsilon))
                                th = np.log(bh / (anchor[1] + epsilon))

                                targets[layer_idx][batch_idx, grid_y, grid_x, anchor_idx, 0] = 1.0
                                targets[layer_idx][batch_idx, grid_y, grid_x, anchor_idx, 1:5] = [tx, ty, tw, th]
                                targets[layer_idx][batch_idx, grid_y, grid_x, anchor_idx, 5 + cls] = 1.0
                    else:
                        # 普通目标的处理方式
                        positive_anchors = np.where(ious > iou_threshold)[0]
                        if len(positive_anchors) > 0:
                            best_anchor_in_layer = positive_anchors[np.argmax(ious[positive_anchors])]
                            if ious[best_anchor_in_layer] > best_iou:
                                best_iou = ious[best_anchor_in_layer]
                                best_layer = layer_idx
                                best_anchor = best_anchor_in_layer

                # 如果大目标已经处理过，跳过常规处理
                if is_large_object:
                    continue

                # 常规目标的最终处理
                if best_iou > 0:
                    stride = self.strides[best_layer]
                    grid_size = target_shapes[best_layer]
                    anchor = self.anchors[best_layer][best_anchor]
                    grid_x = int(cx // stride)
                    grid_y = int(cy // stride)

                    if grid_x >= grid_size[1] or grid_y >= grid_size[0]:
                        continue

                    tx = (cx / stride) - grid_x
                    ty = (cy / stride) - grid_y
                    epsilon = 1e-8
                    tw = np.log(bw / (anchor[0] + epsilon))
                    th = np.log(bh / (anchor[1] + epsilon))

                    targets[best_layer][batch_idx, grid_y, grid_x, best_anchor, 0] = 1.0
                    targets[best_layer][batch_idx, grid_y, grid_x, best_anchor, 1:5] = [tx, ty, tw, th]
                    targets[best_layer][batch_idx, grid_y, grid_x, best_anchor, 5 + cls] = 1.0

        return targets

    def __calculate_iou(self, box, anchors):
        cx, cy, bw, bh = box
        box_x1 = cx - bw / 2
        box_y1 = cy - bh / 2
        box_x2 = cx + bw / 2
        box_y2 = cy + bh / 2
        box_area = bw * bh
        ious = []
        for anchor in anchors:
            aw, ah = anchor
            anchor_x1 = cx - aw / 2
            anchor_y1 = cy - ah / 2
            anchor_x2 = cx + aw / 2
            anchor_y2 = cy + ah / 2
            anchor_area = aw * ah

            inter_x1 = max(box_x1, anchor_x1)
            inter_y1 = max(box_y1, anchor_y1)
            inter_x2 = min(box_x2, anchor_x2)
            inter_y2 = min(box_y2, anchor_y2)
            inter_area = max(0, inter_x2 - inter_x1) * max(0, inter_y2 - inter_y1)

            iou = inter_area / (box_area + anchor_area - inter_area)
            ious.append(iou)
        return np.array(ious)

    def __data_generation(self, image_ids_batch):
        X = []
        boxes_list = []
        classes_list = []
        for image_id in image_ids_batch:
            # 加载图像
            img_path = os.path.join(self.img_dir, f"{image_id}.jpg")
            img, original_shape, scale = self.__preprocess_image(img_path)
            # 确保图像具有正确的形状
            img = tf.reshape(img, (self.image_size[0], self.image_size[1], 3))
            X.append(img.numpy())  # 转换为numpy数组
            # 加载标注
            ann_path = os.path.join(self.ann_dir, f"{image_id}.xml")
            boxes, classes = self.parse_annotation(ann_path)
            # 转换边界框
            if len(boxes) > 0:
                boxes = self.__convert_boxes(boxes, original_shape, scale)
            boxes_list.append(boxes)
            classes_list.append(classes)
        # 确保X是numpy数组，形状为(batch_size, height, width, channels)
        X = np.array(X, dtype=np.float32)
        y = self.__create_yolo_targets(boxes_list, classes_list)

        return X, y


# 定义卷积块
def conv_bn(x, filters, kernel_size, strides=1):
    x = layers.Conv2D(
        filters, kernel_size, strides=strides, padding='same',
        use_bias=False,
        kernel_initializer=tf.keras.initializers.HeNormal()
    )(x)
    x = layers.BatchNormalization()(x)
    x = layers.LeakyReLU(alpha=0.1)(x)
    return x


# 定义残差块
def residual_block(x, filters):
    shortcut = x
    x = conv_bn(x, filters // 2, 1)
    x = conv_bn(x, filters, 3)
    x = layers.Add()([x, shortcut])
    return x


# 定义CSP模块
def csp_block(x, filters, num_blocks):
    x = conv_bn(x, filters, 3)
    route = x

    x = conv_bn(x, filters // 2, 1)
    for _ in range(num_blocks):
        x = residual_block(x, filters // 2)
    x = conv_bn(x, filters // 2, 1)

    route = conv_bn(route, filters // 2, 1)
    x = layers.Concatenate()([x, route])
    x = conv_bn(x, filters, 1)
    return x


# 定义骨干网络
def build_backbone(input_shape):
    inputs = layers.Input(shape=input_shape)
    x = conv_bn(inputs, 32, 3, strides=2)
    x = conv_bn(x, 64, 3, strides=2)
    x = csp_block(x, 64, 1)
    x = conv_bn(x, 128, 3, strides=2)
    x = csp_block(x, 128, 12)  # 增加残差块数量，从6→12
    output1 = x
    x = conv_bn(x, 256, 3, strides=2)
    x = csp_block(x, 256, 12)  # 增加残差块数量，从6→12
    output2 = x
    x = conv_bn(x, 512, 3, strides=2)
    x = csp_block(x, 512, 3)  # 增加残差块数量，从1→3
    output3 = x
    return Model(inputs, [output1, output2, output3], name='backbone')


# 定义颈部网络
def build_neck(output1, output2, output3):
    x = conv_bn(output3, 256, 1)
    x = layers.UpSampling2D(2)(x)
    x = layers.Concatenate()([x, output2])
    x = csp_block(x, 256, 3)  # 增加残差块数量，从1→3
    x = conv_bn(x, 128, 1)
    x = layers.UpSampling2D(2)(x)
    x = layers.Concatenate()([x, output1])
    neck_output1 = csp_block(x, 128, 3)  # 增加残差块数量，从1→3

    x = conv_bn(neck_output1, 256, 3, strides=2)
    x = layers.Concatenate()([x, conv_bn(output2, 256, 1)])
    neck_output2 = csp_block(x, 256, 3)  # 增加残差块数量，从1→3
    x = conv_bn(neck_output2, 512, 3, strides=2)
    x = layers.Concatenate()([x, conv_bn(output3, 512, 1)])
    neck_output3 = csp_block(x, 512, 3)  # 增加残差块数量，从1→3

    return neck_output1, neck_output2, neck_output3


# 定义头部网络
def build_head(x, num_anchors, num_classes):
    x = conv_bn(x, x.shape[-1], 3)
    outputs = layers.Conv2D(num_anchors * (5 + num_classes), 1, padding='same')(x)
    outputs = layers.Reshape(
        (x.shape[1], x.shape[2], num_anchors, 5 + num_classes)
    )(outputs)
    return outputs


# 构建完整的YOLOv5模型
def build_yolov5(input_shape=(320, 320, 3), num_classes=20):
    inputs = layers.Input(shape=input_shape)
    backbone = build_backbone(input_shape)
    output1, output2, output3 = backbone(inputs)
    neck_output1, neck_output2, neck_output3 = build_neck(output1, output2, output3)
    head_output1 = build_head(neck_output1, len(ANCHORS[0]), num_classes)
    head_output2 = build_head(neck_output2, len(ANCHORS[1]), num_classes)
    head_output3 = build_head(neck_output3, len(ANCHORS[2]), num_classes)
    model = Model(inputs, [head_output1, head_output2, head_output3], name='yolov5')

    return model


# 从指定的文本文件中加载图像ID
def load_image_ids(txt_path):
    with open(txt_path, 'r') as f:
        image_ids = [line.strip() for line in f if line.strip() and not line.startswith('#')]
    return image_ids


# 改进的Focal Loss：增加对正样本的关注，特别是大目标
# 降低gamma值使模型不过分关注极难样本
# 增加alpha值使模型更关注正样本
# focal_loss(y_true, y_pred, alpha=0.8, gamma=2)
def focal_loss(y_true, y_pred, alpha=0.8, gamma=2):
    """置信度损失：改进的Focal Loss"""
    BCE = tf.nn.sigmoid_cross_entropy_with_logits(labels=y_true, logits=y_pred)
    alpha_t = y_true * alpha + (1 - y_true) * (1 - alpha)  # 增加alpha值，提高正样本权重
    pt = tf.where(tf.equal(y_true, 1), tf.sigmoid(y_pred), 1 - tf.sigmoid(y_pred))
    focal_weight = alpha_t * tf.pow(1 - pt, gamma)  # 降低gamma值，使模型不过分关注极难样本
    return focal_weight * BCE


# 定义改进的YOLO损失函数
def yolo_loss(y_true, y_pred, anchors, num_classes, ignore_thresh=0.25):
    # 数据形状容错处理
    batch_size = tf.shape(y_pred)[0]
    y_true = tf.cond(
        tf.equal(tf.shape(y_true)[0], batch_size),
        lambda: y_true,
        lambda: y_true[:batch_size]
    )
    # 解析参数
    num_anchors = len(anchors)
    grid_size = tf.shape(y_pred)[1]
    stride = tf.cast(IMAGE_SIZE[0] // grid_size, tf.float32)
    # 重塑预测和真实值
    y_pred = tf.reshape(y_pred, (batch_size, grid_size, grid_size, num_anchors, 5 + num_classes))
    y_true = tf.reshape(y_true, (batch_size, grid_size, grid_size, num_anchors, 5 + num_classes))
    # 提取预测值
    pred_conf = y_pred[..., 0:1]
    pred_xy = y_pred[..., 1:3]
    pred_wh = y_pred[..., 3:5]
    pred_cls = y_pred[..., 5:]
    # 提取真实值
    true_conf = y_true[..., 0:1]
    true_xy = y_true[..., 1:3]
    true_wh = y_true[..., 3:5]
    true_cls = y_true[..., 5:]
    # 生成网格坐标
    grid_x = tf.range(grid_size, dtype=tf.float32)
    grid_y = tf.range(grid_size, dtype=tf.float32)
    grid_x, grid_y = tf.meshgrid(grid_x, grid_y)
    grid_x = tf.reshape(grid_x, (1, grid_size, grid_size, 1, 1))
    grid_y = tf.reshape(grid_y, (1, grid_size, grid_size, 1, 1))
    grid = tf.concat([grid_x, grid_y], axis=-1)

    # 改进1: 大目标边界框损失加权
    # 计算目标实际宽高
    true_box_wh_abs = tf.exp(true_wh) * tf.cast(anchors, tf.float32)
    # 计算目标面积
    box_area = true_box_wh_abs[..., 0:1] * true_box_wh_abs[..., 1:2]
    # 为大目标增加权重（面积越大，权重越高，但有上限）
    large_object_weight = tf.minimum(1.0 + box_area / 10000.0, 3.0)  # 自定义权重函数
    # 原始的box_loss_scale
    box_loss_scale = tf.maximum(
        2.0 - tf.exp(true_wh[..., 0:1]) * tf.exp(true_wh[..., 1:2]) / 3,
        1
    )
    # 结合两种权重
    combined_scale = box_loss_scale * large_object_weight

    # 计算边界框坐标损失
    xy_loss = true_conf * combined_scale * tf.reduce_sum(
        tf.square(true_xy - pred_xy),
        axis=-1,
        keepdims=True
    )
    # 计算边界框宽高损失
    wh_loss = true_conf * combined_scale * tf.reduce_sum(
        tf.square(true_wh - pred_wh),
        axis=-1,
        keepdims=True
    )

    # 改进2: 改进的置信度损失计算
    # 正样本置信度损失
    conf_loss_pos = focal_loss(true_conf, pred_conf, alpha=0.8, gamma=2)
    # 计算预测和真实边界框
    pred_box_xy = (tf.sigmoid(pred_xy) + grid) * stride
    pred_box_wh = tf.exp(pred_wh) * tf.cast(anchors, tf.float32)
    pred_box_min = pred_box_xy - pred_box_wh / 2
    pred_box_max = pred_box_xy + pred_box_wh / 2
    true_box_xy = (true_xy + grid) * stride
    true_box_wh = tf.exp(true_wh) * tf.cast(anchors, tf.float32)
    true_box_min = true_box_xy - true_box_wh / 2
    true_box_max = true_box_xy + true_box_wh / 2
    # 计算IoU
    intersect_min = tf.maximum(pred_box_min, true_box_min)
    intersect_max = tf.minimum(pred_box_max, true_box_max)
    intersect_wh = tf.maximum(intersect_max - intersect_min, 0.0)
    intersect_area = intersect_wh[..., 0] * intersect_wh[..., 1]
    pred_box_area = pred_box_wh[..., 0] * pred_box_wh[..., 1]
    true_box_area = true_box_wh[..., 0] * true_box_wh[..., 1]
    union_area = pred_box_area + true_box_area - intersect_area
    iou = intersect_area / (union_area + 1e-6)
    # 改进3: 为大目标降低ignore阈值
    # 计算目标面积用于调整ignore阈值
    box_area = true_box_wh[..., 0] * true_box_wh[..., 1]
    # 大目标使用更低的ignore阈值
    dynamic_ignore_thresh = tf.where(
        box_area > 5000,  # 大目标判断阈值
        0.2,  # 大目标ignore阈值更低
        ignore_thresh  # 小目标使用默认阈值
    )
    # 添加维度以匹配max_iou形状
    dynamic_ignore_thresh = tf.expand_dims(dynamic_ignore_thresh, axis=-1)
    # 处理max_iou维度
    max_iou = tf.reduce_max(iou, axis=-1, keepdims=True)
    if tf.rank(max_iou) == 4:
        max_iou = tf.expand_dims(max_iou, axis=3)
        max_iou = tf.tile(max_iou, [1, 1, 1, num_anchors, 1])
    # 根据目标大小动态调整忽略掩码
    ignore_mask = tf.cast(max_iou < dynamic_ignore_thresh, tf.float32)
    # 负样本置信度损失
    conf_loss_neg = ignore_mask * (1 - true_conf) * tf.nn.sigmoid_cross_entropy_with_logits(
        labels=y_true[..., 0:1], logits=pred_conf
    )
    # 计算置信度损失
    conf_loss = conf_loss_pos + conf_loss_neg

    # 类别损失
    cls_loss = true_conf * tf.nn.sigmoid_cross_entropy_with_logits(
        labels=true_cls,
        logits=pred_cls
    )

    # 改进4: 调整损失权重，增加置信度和大目标的权重
    total_loss = (
            tf.reduce_mean(xy_loss) +
            tf.reduce_mean(wh_loss) +
            tf.reduce_mean(conf_loss) * 2.0 +  # 增加置信度损失权重
            tf.reduce_mean(cls_loss)
    )
    return total_loss, xy_loss, wh_loss, conf_loss, cls_loss


def calculate_iou(box1, box2):
    """Calculate IoU between two bounding boxes [xmin, ymin, xmax, ymax]."""
    x1, y1, x2, y2 = box1
    x1g, y1g, x2g, y2g = box2

    # Calculate intersection area
    inter_x1 = max(x1, x1g)
    inter_y1 = max(y1, y1g)
    inter_x2 = min(x2, x2g)
    inter_y2 = min(y2, y2g)
    inter_area = max(0, inter_x2 - inter_x1) * max(0, inter_y2 - inter_y1)

    # Calculate union area
    box1_area = (x2 - x1) * (y2 - y1)
    box2_area = (x2g - x1g) * (y2g - y1g)
    union_area = box1_area + box2_area - inter_area

    # Calculate IoU
    iou = inter_area / union_area if union_area > 0 else 0
    return iou

# 定义主函数
def main():
    # 加载并初始化训练数据集
    print("加载训练集...")
    train_image_ids = load_image_ids(TRAIN_TXT)
    train_dataset = VOCDataset(
        train_image_ids,
        TRAIN_IMAGES,
        TRAIN_ANNOTATIONS,
        IMAGE_SIZE,
        BATCH_SIZE,
        ANCHORS,
        STRIDES
    )
    print("已加载训练集...")
    # 加载并初始化测试数据集
    print("加载测试集...")
    test_image_ids = load_image_ids(TEST_TXT)
    test_dataset = VOCDataset(
        test_image_ids,
        TRAIN_IMAGES,
        TRAIN_ANNOTATIONS,
        IMAGE_SIZE,
        BATCH_SIZE,
        ANCHORS,
        STRIDES,
        shuffle=False
    )
    print("已加载测试集...")
    # 构建模型
    print("构建YOLOv5模型...")
    model = build_yolov5(input_shape=(*IMAGE_SIZE, 3), num_classes=NUM_CLASSES)
    print("已构建YOLOv5模型...")

    # 定义模型训练优化器
    total_steps = len(train_dataset) * EPOCHS
    warmup_steps = len(train_dataset) * WARMUP_EPOCHS

    class WarmUpCosineDecay(tf.keras.optimizers.schedules.LearningRateSchedule):
        def __init__(self, initial_learning_rate, warmup_steps, cosine_schedule):
            super(WarmUpCosineDecay, self).__init__()
            self.initial_learning_rate = initial_learning_rate
            self.warmup_steps = warmup_steps
            self.cosine_schedule = cosine_schedule

        def __call__(self, step):
            warmup_lr = self.initial_learning_rate * tf.cast(step, tf.float32) / tf.cast(self.warmup_steps, tf.float32)
            return tf.cond(
                step < self.warmup_steps,
                lambda: warmup_lr,
                lambda: self.cosine_schedule(step - self.warmup_steps)
            )

    cosine_schedule = CosineDecayRestarts(
        initial_learning_rate=LEARNING_RATE,
        first_decay_steps=total_steps // 3,
        t_mul=2.0,
        m_mul=0.7
    )
    lr_schedule = WarmUpCosineDecay(LEARNING_RATE, warmup_steps, cosine_schedule)
    optimizer = optimizers.Adam(learning_rate=lr_schedule, beta_1=MOMENTUM)

    # 自定义单步训练逻辑
    @tf.function
    def train_step(images, targets):
        with tf.GradientTape() as tape:
            predictions = model(images, training=True)
            total_loss = 0
            scale_xy_loss = []
            scale_wh_loss = []
            scale_conf_loss = []
            scale_cls_loss = []
            for i in range(3):
                loss, xy, wh, conf, cls = yolo_loss(targets[i], predictions[i], ANCHORS[i], NUM_CLASSES)
                total_loss += loss
                scale_xy_loss.append(tf.reduce_mean(xy))
                scale_wh_loss.append(tf.reduce_mean(wh))
                scale_conf_loss.append(tf.reduce_mean(conf))
                scale_cls_loss.append(tf.reduce_mean(cls))
            avg_xy = tf.reduce_mean(scale_xy_loss)
            avg_wh = tf.reduce_mean(scale_wh_loss)
            avg_conf = tf.reduce_mean(scale_conf_loss)
            avg_cls = tf.reduce_mean(scale_cls_loss)
            total_loss /= 3
        gradients = tape.gradient(total_loss, model.trainable_variables)
        gradients, _ = tf.clip_by_global_norm(gradients, 3.0)
        optimizer.apply_gradients(zip(gradients, model.trainable_variables))
        return total_loss, avg_xy, avg_wh, avg_conf, avg_cls

    # 训练模型
    print("开始训练...")
    time_start = time.time()
    # 初始化损失纪录列表
    batch_total_losses = []
    batch_xy_losses = []
    batch_wh_losses = []
    batch_conf_losses = []
    batch_cls_losses = []
    epoch_total_losses = []
    epoch_xy_losses = []
    epoch_wh_losses = []
    epoch_conf_losses = []
    epoch_cls_losses = []

    # 早停参数
    EARLY_STOPPING_PATIENCE = 5
    MIN_DELTA = 0.001
    best_val_loss = float('inf')
    patience_counter = 0

    for epoch in range(EPOCHS):
        print(f"\nEpoch {epoch + 1}/{EPOCHS}")
        total_train_loss = 0
        total_xy = 0
        total_wh = 0
        total_conf = 0
        total_cls = 0
        for step, (images, targets) in enumerate(train_dataset):
            loss, xy, wh, conf, cls = train_step(images, targets)
            total_train_loss += loss
            total_xy += xy
            total_wh += wh
            total_conf += conf
            total_cls += cls

            batch_total_losses.append(loss.numpy())
            batch_xy_losses.append(xy.numpy())
            batch_wh_losses.append(wh.numpy())
            batch_conf_losses.append(conf.numpy())
            batch_cls_losses.append(cls.numpy())
            if (step + 1) % 30 == 0:
                print(f"Step {step + 1}/{len(train_dataset)}, Loss: {loss.numpy():.4f}")
        avg_total = total_train_loss / len(train_dataset)
        avg_xy = total_xy / len(train_dataset)
        avg_wh = total_wh / len(train_dataset)
        avg_conf = total_conf / len(train_dataset)
        avg_cls = total_cls / len(train_dataset)

        epoch_total_losses.append(avg_total.numpy())
        epoch_xy_losses.append(avg_xy.numpy())
        epoch_wh_losses.append(avg_wh.numpy())
        epoch_conf_losses.append(avg_conf.numpy())
        epoch_cls_losses.append(avg_cls.numpy())
        print(f"平均训练损失: {avg_total:.4f}")

        # 验证步骤
        val_loss = 0.0
        batch_count = 0
        # 随机抽取少量样本进行验证
        import random
        # 获取数据集长度并生成随机索引
        dataset_size = len(test_dataset)
        indices = list(range(dataset_size))
        random.shuffle(indices)
        sampled_indices = indices[:5]  # 取5个随机批次的索引
        sampled_dataset = [test_dataset[i] for i in sampled_indices]
        for val_images, val_targets in sampled_dataset:
            batch_count += 1
            val_predictions = model(val_images, training=False)
            total_val_loss = 0
            for i in range(3):
                loss, _, _, _, _ = yolo_loss(val_targets[i], val_predictions[i], ANCHORS[i], NUM_CLASSES)
                total_val_loss += loss
            val_loss += total_val_loss / 3
        avg_val_loss = val_loss / batch_count if batch_count > 0 else 0.0
        print(f"平均验证损失: {avg_val_loss:.4f}")

        # 早停检查
        if avg_val_loss < best_val_loss - MIN_DELTA:
            best_val_loss = avg_val_loss
            patience_counter = 0
            model.save("best_model_optimized.keras")
            print("验证损失改善，保存最佳优化模型。")
        else:
            patience_counter += 1
            print(f"早停计数器: {patience_counter}/{EARLY_STOPPING_PATIENCE}")
            if patience_counter >= EARLY_STOPPING_PATIENCE:
                print(f"早停条件满足，停止训练。")
                break

    # 保存模型
    model.save("YOLOv5_optimized.keras")
    print(f"优化模型已保存: YOLOv5_optimized.keras")
    time_end = time.time()
    print("模型训练时间:", time_end - time_start, "s")

    # 绘制损失曲线
    plt.figure(figsize=(16, 12))
    plt.subplot(2, 3, 1)
    plt.plot(batch_total_losses, label='Total Loss')
    plt.title('Batch: Total Loss')
    plt.xlabel('Batch')
    plt.ylabel('Loss')
    plt.grid(True)
    plt.legend()

    plt.subplot(2, 3, 2)
    plt.plot(batch_xy_losses, label='XY Loss', color='orange')
    plt.title('Batch: XY Loss')
    plt.xlabel('Batch')
    plt.ylabel('Loss')
    plt.grid(True)
    plt.legend()

    plt.subplot(2, 3, 3)
    plt.plot(batch_wh_losses, label='WH Loss', color='green')
    plt.title('Batch: WH Loss')
    plt.xlabel('Batch')
    plt.ylabel('Loss')
    plt.grid(True)
    plt.legend()

    plt.subplot(2, 3, 4)
    plt.plot(batch_conf_losses, label='Confidence Loss', color='red')
    plt.title('Batch: Conf Loss')
    plt.xlabel('Batch')
    plt.ylabel('Loss')
    plt.grid(True)
    plt.legend()

    plt.subplot(2, 3, 5)
    plt.plot(batch_cls_losses, label='Class Loss', color='purple')
    plt.title('Batch: Class Loss')
    plt.xlabel('Batch')
    plt.ylabel('Loss')
    plt.grid(True)
    plt.legend()

    plt.subplot(2, 3, 6)
    plt.plot(epoch_total_losses, label='Total', color='blue')
    plt.plot(epoch_xy_losses, label='XY', color='orange')
    plt.plot(epoch_wh_losses, label='WH', color='green')
    plt.plot(epoch_conf_losses, label='Conf', color='red')
    plt.plot(epoch_cls_losses, label='Class', color='purple')
    plt.title('Epoch Average Loss')
    plt.xlabel('Epoch')
    plt.ylabel('Avg Loss')
    plt.grid(True)
    plt.legend()

    plt.tight_layout()
    plt.savefig('loss_curves_optimized.png', dpi=300)
    plt.show()
    print("优化后的损失曲线已保存为 loss_curves_optimized.png")


# 运行主函数
if __name__ == "__main__":
    main()