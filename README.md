# YOLOv5ForKeras

这是一个基于Keras实现的YOLOv5目标检测算法项目，支持模型训练和推理。

## 项目结构

```
├── main.py              # 主程序，包含模型定义、训练逻辑和数据集处理
├── inference_demo.py    # 推理演示脚本
├── best_model_optimized.keras  # 预训练模型
├── README.md            # 项目说明文档
└── requirements.txt     # 依赖包列表
```

## 功能特性

- 基于Keras实现YOLOv5目标检测算法
- 支持VOC2007数据集训练和验证
- 实现了多种数据增强技术（Mosaic等）
- 提供模型推理和结果可视化功能
- 针对大目标检测进行了优化

## 环境配置

1. 安装依赖包：
```bash
pip install -r requirements.txt
```

2. 准备数据集：
   - 项目默认使用VOC2007数据集
   - 数据集路径配置在main.py文件中的VOC_ROOT变量

## 使用方法

### 模型训练

运行main.py文件进行模型训练：
```bash
python main.py
```

训练参数可以在main.py中修改，主要参数包括：
- IMAGE_SIZE：输入图像尺寸
- BATCH_SIZE：批次大小
- EPOCHS：训练轮数
- LEARNING_RATE：学习率
- NUM_CLASSES：类别数量

### 模型推理

使用inference_demo.py进行模型推理：
```bash
python inference_demo.py
```

推理脚本会加载预训练模型，对图像进行目标检测并显示结果。

## 模型说明

- 项目包含优化的锚框配置，更适合检测不同尺度的目标
- 实现了改进的损失函数，包括focal_loss
- 支持多尺度特征融合，提高检测精度

## 注意事项

- 确保已正确配置GPU环境以加速训练
- 数据集路径需要根据实际情况修改
- 如需使用自定义数据集，需要修改数据加载和预处理部分的代码

## 许可证

本项目采用MIT许可证 - 详见LICENSE文件