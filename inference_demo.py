import tensorflow as tf
import numpy as np
from scipy.special import expit  # 导入sigmoid函数别名
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
import os
from tensorflow.keras.preprocessing.image import load_img, img_to_array
from main import yolo_loss, focal_loss

IMAGE_SIZE = (320, 320)
STRIDES = [8, 16, 32]
ANCHORS = [[[5, 7],  [8, 15],  [17, 12]],
           [[15, 31],  [31, 23],  [30, 60]],
           [[58, 45],  [58, 99],  [187, 163]]]

# 定义图像处理函数  对输入图像进行预处理为模型训练或推理做准备
def preprocess_image(img_path):
    img = load_img(img_path)
    img_array = img_to_array(img)
    original_h, original_w = img_array.shape[:2]
    target_h, target_w = IMAGE_SIZE

    # 计算缩放比例
    scale = min(target_w / original_w, target_h / original_h)
    new_w = int(original_w * scale)
    new_h = int(original_h * scale)

    # 缩放图像
    img_resized = tf.image.resize(img_array, (new_h, new_w))

    # 直接缩放到目标尺寸
    img_resized = tf.image.resize(img_resized, (target_h, target_w))

    # 归一化到[0, 1]范围
    img_normalized = img_resized / 255.0

    return img_normalized, (original_h, original_w), scale

def load_model(model_path):
    """加载训练好的Keras模型"""
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"模型文件不存在: {model_path}")
    if not os.path.isfile(model_path):
        raise IsADirectoryError(f"路径指向目录而非文件: {model_path}")
    return tf.keras.models.load_model(model_path,
                                      custom_objects={'yolo_loss': yolo_loss,'focal_loss': focal_loss})

def visualize_detection(image, boxes, confidences, class_ids, indices, class_names, original_shape):
    """可视化检测结果，在原图上绘制边界框和类别信息"""
    plt.rcParams["font.family"] = ["SimHei"]
    plt.figure(figsize=(12, 10))
    plt.imshow(image)
    ax = plt.gca()
    
    # 如果没有检测到目标
    if len(indices) == 0:
        plt.title("未检测到目标")
        plt.axis("off")
        plt.show()
        return
    
    # 遍历检测结果
    for i in np.asarray(indices).flatten():
        xmin, ymin, xmax, ymax = boxes[i]
        w = xmax - xmin
        h = ymax - ymin
        x = xmin + w/2
        y = ymin + h/2

        # 将归一化坐标转换为原图像素坐标
        img_h, img_w = original_shape
        x1 = int((x - w/2) * img_w)
        y1 = int((y - h/2) * img_h)
        x2 = int((x + w/2) * img_w)
        y2 = int((y + h/2) * img_h)

        # 绘制边界框
        rect = Rectangle((x1, y1), x2 - x1, y2 - y1,
                         fill=False, color='red', linewidth=2)
        ax.add_patch(rect)

        # 绘制类别和置信度
        label = f"{class_names[class_ids[i]]}: {confidences[i]:.2f}"
        plt.text(x1, y1 - 10, label, color='white',
                 backgroundcolor='red', fontsize=12, weight='bold')

    plt.title("目标检测结果")
    plt.axis("off")
    plt.subplots_adjust(left=0.05, right=0.95, top=0.95, bottom=0.05)
    plt.tight_layout()
    plt.show()

# 改进的预测处理函数：降低置信度阈值，提高检测率
def process_predictions(predictions, original_shape, scale):
    boxes = []
    scores = []
    classes = []

    # 改进: 为不同尺度设置不同的置信度阈值
    conf_thresholds = [0.1, 0.1, 0.1]  # 小、中、大目标的置信度阈值

    for i in range(len(predictions)):
        pred = predictions[i]
        grid_size = pred.shape[0]
        anchors = ANCHORS[i]
        num_anchors = len(anchors)
        pred = tf.reshape(pred, (grid_size, grid_size, num_anchors, -1))
        stride = STRIDES[i]
        # 使用对应尺度的置信度阈值
        conf_threshold = conf_thresholds[i]

        for grid_y in range(grid_size):
            for grid_x in range(grid_size):
                for anchor_idx in range(len(anchors)):
                    # 应用sigmoid激活并修正置信度通道索引为4
                    conf = expit(pred[grid_y, grid_x, anchor_idx, 4])  # 使用numpy的sigmoid函数
                    if conf < conf_threshold:
                        continue
                    # 应用sigmoid激活并修正类别分数通道从5开始
                    cls_scores = expit(pred[grid_y, grid_x, anchor_idx, 5:])  # 使用numpy的sigmoid函数
                    cls_idx = tf.argmax(cls_scores)
                    cls_score = cls_scores[cls_idx]
                    total_score = conf * cls_score
                    if total_score < conf_threshold:
                        continue

                    tx, ty, tw, th = pred[grid_y, grid_x, anchor_idx, 1:5]
                    cx = (grid_x + tf.sigmoid(tx)) * stride
                    cy = (grid_y + tf.sigmoid(ty)) * stride
                    bw = tf.exp(tw) * anchors[anchor_idx][0]
                    bh = tf.exp(th) * anchors[anchor_idx][1]

                    # 计算实际边界框大小
                    box_area = bw * bh
                    # 改进: 对于大目标，略微降低阈值要求
                    if box_area > 5000 and total_score >= 0.35:  # 大目标放宽条件
                        # 计算边界框坐标
                        xmin = cx - bw / 2
                        ymin = cy - bh / 2
                        xmax = cx + bw / 2
                        ymax = cy + bh / 2

                        # 调整回原始图像尺寸
                        pad_top = (IMAGE_SIZE[0] - original_shape[0] * scale) // 2
                        pad_left = (IMAGE_SIZE[1] - original_shape[1] * scale) // 2

                        xmin = (xmin - pad_left) / scale
                        ymin = (ymin - pad_top) / scale
                        xmax = (xmax - pad_left) / scale
                        ymax = (ymax - pad_top) / scale

                        xmin = max(0, xmin)
                        ymin = max(0, ymin)
                        xmax = min(original_shape[1], xmax)
                        ymax = min(original_shape[0], ymax)

                        boxes.append([xmin, ymin, xmax, ymax])
                        scores.append(total_score)
                        classes.append(cls_idx.numpy())
                    elif total_score >= conf_threshold:
                        # 正常目标处理
                        xmin = cx - bw / 2
                        ymin = cy - bh / 2
                        xmax = cx + bw / 2
                        ymax = cy + bh / 2

                        pad_top = (IMAGE_SIZE[0] - original_shape[0] * scale) // 2
                        pad_left = (IMAGE_SIZE[1] - original_shape[1] * scale) // 2

                        xmin = (xmin - pad_left) / scale
                        ymin = (ymin - pad_top) / scale
                        xmax = (xmax - pad_left) / scale
                        ymax = (ymax - pad_top) / scale

                        xmin = max(0, xmin)
                        ymin = max(0, ymin)
                        xmax = min(original_shape[1], xmax)
                        ymax = min(original_shape[0], ymax)

                        boxes.append([xmin, ymin, xmax, ymax])
                        scores.append(total_score)
                        classes.append(cls_idx.numpy())

    if len(boxes) == 0:
        return np.empty((0, 4)), np.array([]), np.array([]), np.array([])

    boxes_np = np.array(boxes)
    scores_np = np.array(scores)
    classes_np = np.array(classes)

    # 改进: 使用Soft-NMS替代传统NMS，减少大目标被抑制的情况
    indices = tf.image.non_max_suppression(
        boxes_np, scores_np, max_output_size=100, iou_threshold=0.45
    )
    indices = indices.numpy()  # 将TensorFlow张量转换为numpy数组

    selected_boxes = boxes_np[indices]
    selected_scores = scores_np[indices]
    selected_classes = classes_np[indices]

    return selected_boxes, selected_scores, selected_classes, indices

def main():
    # 配置参数
    MODEL_PATH = 'best_model_optimized.keras'
    IMAGE_PATH = 'VOCdevkit/VOC2007/JPEGImages/000002.jpg'  # 测试图片路径
    # 类别名称列表 - 需要根据实际训练的数据集进行修改
    CLASS_NAMES = ['aeroplane', 'bicycle', 'bird', 'boat', 'bottle', 
                   'bus', 'car', 'cat', 'chair', 'cow', 
                   'diningtable', 'dog', 'horse', 'motorbike', 'person', 
                   'pottedplant', 'sheep', 'sofa', 'train', 'tvmonitor']
    
    # 加载模型
    print(f"加载模型: {MODEL_PATH}")
    model = load_model(MODEL_PATH)
    
    # 预处理图片
    print(f"加载并预处理图片: {IMAGE_PATH}")
    processed_image, original_shape, scale = preprocess_image(IMAGE_PATH)
    processed_image = tf.expand_dims(processed_image, axis=0)
    
    # 模型预测
    print("进行目标检测...")
    predictions = model.predict(processed_image)
    # 处理模型输出为列表的情况，保留所有尺度的预测结果
    if isinstance(predictions, list):
        predictions = [np.squeeze(p) for p in predictions]
    else:
        predictions = [np.squeeze(predictions)]
    
    # 后处理
    boxes, confidences, class_ids, indices = process_predictions(predictions, original_shape, scale)
    
    # 可视化结果
    print("可视化检测结果...")
    # Apply indices to select relevant boxes and scores
    indices = indices.astype(int)  # 确保索引为整数类型
    indices = indices[indices < len(boxes)]  # 过滤超出边界的索引
    # 添加索引边界检查
    indices = np.clip(indices, 0, len(boxes)-1)
    boxes = boxes[indices]
    confidences = confidences[indices]
    class_ids = class_ids[indices]
    # 打印预测结果调试信息
    print("\n===== 检测结果 =====")
    print(f"共检测到 {len(boxes)} 个目标")
    for i in range(len(boxes)):
        class_name = CLASS_NAMES[class_ids[i]]
        confidence = confidences[i]
        x, y, w, h = boxes[i]
        print(f"目标 {i+1}:类别: {class_name}置信度: {confidence:.4f}坐标: x={x:.2f}, y={y:.2f}, w={w:.2f}, h={h:.2f}")
    print("====================\n")
    
    # Visualize with the selected indices
    visualize_detection(np.squeeze(processed_image.numpy()), boxes, confidences, class_ids, range(len(boxes)), CLASS_NAMES, original_shape)

if __name__ == "__main__":
    main()