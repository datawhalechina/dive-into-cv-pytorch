import os
from PIL import Image, ImageDraw
import numpy as np

image_size = 256
seed= 42
rng = np.random.default_rng(seed)
# 蓝色背景
bg_color = (173, 216, 230)

# 创建 RGB 原始背景图
image = Image.new(
    mode="RGB",
    size=(image_size, image_size),
    color=bg_color
)

# 创建单通道灰度图 Mask, "L" 表示 8 位灰度图
# 初始值为 0，表示所有像素都是背景
mask = Image.new(
    mode="L",
    size=(image_size, image_size),
    color=0
)

# 分别创建图像和 掩码Mask 的绘图对象
draw_image = ImageDraw.Draw(image)
draw_mask = ImageDraw.Draw(mask)

# 绘制圆
radius = 35  # 设置圆的半径
# 圆心位于图像左半部分
# radius + 2 是为了保证圆形不会贴边，留出约 2 个像素的边距
# image_size // 2 - radius 是为了让圆形不要越过图片中线, 我们将圆形绘制在左边，正方形绘制在右边
# image_size - radius - 2 防止圆形超出图像的下边界，并保留约 2 个像素的边距
# 修改：将圆形放在图像中央偏左的位置，并让圆心处于垂直方向的中间
circle_cx = image_size // 2 - 45
circle_cy = image_size // 2
circle_box = (
    circle_cx - radius,
    circle_cy - radius,
    circle_cx + radius,
    circle_cy + radius
)
# 在原始图像上绘制红色圆形
# PIL 中椭圆使用外接矩形表示，将外接矩形设置为正方形，那里里面的椭圆就是圆形了
circle_color = (255, 140, 140)
draw_image.ellipse(
    circle_box,
    fill=circle_color
)

# 将圆形区域同步绘制到 Mask 中，255 表示前景
draw_mask.ellipse(
    circle_box,
    fill=255
)

# 绘制正方形
# 随机生成正方形边长
square_size = 70
# 正方形位于图像右半部分
# 修改：将正方形放在图像中央偏右的位置，并让它处于垂直方向的中间
square_x = image_size // 2 + 10
square_y = image_size // 2 - square_size // 2
# 在原始图像上绘制橙色方形
square_color = (255, 165, 0)
square_box = (
    square_x,
    square_y,
    square_x + square_size,
    square_y + square_size
)
draw_image.rectangle(
    square_box,
    fill=square_color
)

# 将正方形区域同步绘制到 Mask 中，255 表示前景
draw_mask.rectangle(
    square_box,
    fill=255
)

img_save_path = "your path"
mask_save_path = "your path"

# 原始彩色图像保存路径
image_path = os.path.join(
    img_save_path,
    "generated_image.png"
)

# Mask 保存路径
mask_path = os.path.join(
    mask_save_path,
    "generated_mask.png"
)

# 保存原始图像
image.save(image_path)

# 保存 Mask
mask.save(mask_path)

print("原始图像已保存到：")
print(image_path)

print("Mask 已保存到：")
print(mask_path)
