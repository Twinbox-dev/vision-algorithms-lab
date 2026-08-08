import cv2
import numpy as np
import math

def cylindrical_projection(image, focal_length=None, angle_range=360):
    """
    参数:
    image: 输入图像 (BGR格式)
    focal_length: 焦距，如果为None则使用图像宽度的一半
    angle_range: 映射的角度范围(度)，360为完整圆柱，180为半圆柱等

    返回:
    projected: 圆柱投影后的图像
    """
    # 获取图像尺寸
    h, w = image.shape[:2]

    # 设置焦距 | 不知道真实内参时，假设一个标准模型
    if focal_length is None:
        focal_length = (w + h) / 2  # 默认使用图像宽度和高度的均值作为焦距

    # 将角度范围转换为弧度
    max_theta = np.radians(angle_range / 2)

    # 修正：限制输出图像尺寸不超过原始图像的2倍
    projected_w = min(int(2 * focal_length * np.tan(max_theta)), w * 2) if angle_range < 360 else w
    projected_h = int(image.shape[0] * 1.5)

    # 创建输出图像
    projected = np.zeros((projected_h, projected_w, 3), dtype=np.uint8)

    # 图像中心点
    center_x, center_y = w // 2, h // 2
    proj_center_x = projected_w // 2

    # 圆柱映射
    for y_proj in range(projected_h):
        for x_proj in range(projected_w):

            # 计算在原始图像中的x坐标
            x_rel = x_proj - proj_center_x  # 相对于中心的x坐标
            theta = np.arctan2(x_rel, focal_length) # 计算角度
            x_orig = focal_length * np.tan(theta) + center_x # 计算原始图像中的x坐标

            # y坐标的映射（保持线性关系）
            # 计算圆柱面上的高度比例
            y_rel = y_proj - projected_h // 2  # 相对于中心的y坐标,使用投影图像的中心
            scale = focal_length / np.sqrt(focal_length ** 2 + x_rel ** 2)  # 缩放因子
            y_orig = y_rel / scale + center_y   # 计算原始图像中的y坐标

            # 双线性插值获取像素值
            if 0 <= x_orig < w - 1 and 0 <= y_orig < h - 1:
                x1, y1 = int(x_orig), int(y_orig)
                x2, y2 = x1 + 1, y1 + 1

                dx = x_orig - x1
                dy = y_orig - y1

                # 获取四个邻域像素
                pixels = [
                    image[y1, x1], image[y1, x2],
                    image[y2, x1], image[y2, x2]
                ]

                # 双线性插值
                top = (1 - dx) * pixels[0] + dx * pixels[1]
                bottom = (1 - dx) * pixels[2] + dx * pixels[3]
                new_pixel = (1 - dy) * top + dy * bottom

                projected[y_proj, x_proj] = new_pixel.astype(np.uint8)

    return projected


def demo_cylindrical_projection():
    checkerboard = cv2.imread(r"__Data__\Input\B3.jpg")

    # 方法1: 完整圆柱投影
    print("应用完整圆柱投影(360度)...")
    cylindrical_full = cylindrical_projection(checkerboard, focal_length=None, angle_range=360)

    # # 方法2: 半圆柱投影
    # print("应用半圆柱投影(180度)...")
    # cylindrical_half = cylindrical_projection(checkerboard, focal_length=400, angle_range=180)
    #     cv2.imshow('Half Cylindrical Projection (180°)', cylindrical_half)


    cv2.imshow('Original Checkerboard', checkerboard)
    cv2.imshow('Full Cylindrical Projection (360°)', cylindrical_full)
    cv2.imwrite(r"C:\Users\23506\Desktop\2.png", cylindrical_full)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

demo_cylindrical_projection()






