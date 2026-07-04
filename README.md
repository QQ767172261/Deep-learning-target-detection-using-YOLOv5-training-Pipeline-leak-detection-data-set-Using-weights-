深度学习目标检测使用YOLOv5训练  管道泄露检测数据集 利用权重来识别管道泄漏的检测

@[toc]
以下文字及代码仅供参考。


管道泄露检测数据集模型4392张 1类 YOLO

![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/dbccb8402bb14909bfb89583fa7ff0b8.png)

类别	图片数量	标注框数量
leak	4392	4766
训练集图片数量	3513	无
验证集图片数量	879	无
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/87b64551341a4d7bb2c41a8c16c87b6c.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/eb90bee1090242f08eb1b18a998f67d4.png)
1
![在这里插入图片描述](https://i-blog.csdnimg.cn/direct/a9d97a04cf3d4fdfb30712e2e1a94355.png)
针对你的管道泄露检测YOLO数据集，集训练模型、评估性能以及进行推理。我们将以YOLOv5为例进行说明。

### 数据准备

首先，确保你的数据集已经按照YOLO格式进行了标注，并且已划分成训练集和验证集。每个图像的标签文件（.txt）应该与对应的图像文件同名但扩展名为.txt，放在相应的目录下（例如：`train/` 和 `val/`）。这些标签文件中每一行代表一个目标，格式如下：

```
<class_index> <x_center> <y_center> <width> <height>
```

其中 `<class_index>` 是类别的索引值（在你的案例中是0，因为只有一个类别`leak`），其余参数都是相对于图像宽度和高度的比例值。

创建一个`data.yaml`文件来定义数据集路径和类别信息：

```yaml
train: ./path/to/train/images/
val: ./path/to/val/images/

nc: 1  # 类别数量
names: ['leak']  # 类别名称列表
```

请将`./path/to/train/images/`和`./path/to/val/images/`替换为你的实际路径。

### 训练模型

接下来，我们可以使用YOLOv5来训练模型。如果你还没有安装YOLOv5，可以通过以下命令从GitHub克隆仓库并安装依赖：

```bash
git clone https://github.com/ultralytics/yolov5.git
cd yolov5
pip install -r requirements.txt
```

然后，使用下面的命令开始训练：

```bash
python train.py --img 640 --batch 16 --epochs 300 --data ./path/to/data.yaml --weights yolov5s.pt --cache
```

- `--img 640` 设置输入图像的尺寸。
- `--batch 16` 设置批大小，根据你的GPU内存调整。
- `--epochs 300` 设置训练周期数。
- `--data ./path/to/data.yaml` 指定数据配置文件路径。
- `--weights yolov5s.pt` 使用YOLOv5s作为预训练权重，你可以选择其他版本如`yolov5m.pt`, `yolov5l.pt`等。
- `--cache` 缓存图像到RAM，可以加速训练过程。

### 模型评估

训练完成后，YOLOv5会自动对验证集进行评估，并输出包括精确率（precision）、召回率（recall）、F1分数、mAP@0.5在内的多种指标。

要手动评估模型，可以使用以下命令：

```bash
python val.py --weights ./runs/train/exp/weights/best.pt --data ./path/to/data.yaml --img 640 --task val
```

这将给出模型在验证集上的表现情况。

### 推理与可视化

最后，你可以加载训练好的模型进行推理并可视化结果。以下是示例代码：

```python
from pathlib import Path
import cv2
from IPython.display import Image, display
from models.experimental import attempt_load
from utils.general import non_max_suppression, scale_coords
from utils.plots import plot_one_box

# 加载模型
weights = './runs/train/exp/weights/best.pt'
model = attempt_load(weights, map_location='cpu')

# 图像预处理和推理
def detect_leak(model, img_path):
    img = cv2.imread(img_path)
    img_resized = cv2.resize(img, (640, 640))
    img_tensor = torch.from_numpy(img_resized).to('cpu').float() / 255.0
    img_tensor = img_tensor.permute(2, 0, 1).unsqueeze(0)

    pred = model(img_tensor)[0]
    pred = non_max_suppression(pred, 0.25, 0.45, classes=None, agnostic=False)

    for i, det in enumerate(pred):  # detections per image
        if len(det):
            det[:, :4] = scale_coords(img_tensor.shape[2:], det[:, :4], img.shape).round()
            for *xyxy, conf, cls in reversed(det):
                label = f'{model.names[int(cls)]} {conf:.2f}'
                plot_one_box(xyxy, img, label=label, color=(0, 255, 0), line_thickness=3)

    cv2.imshow("Detection", img)
    cv2.waitKey(0)

# 示例调用
detect_leak(model, 'your_test_image.png')
```


