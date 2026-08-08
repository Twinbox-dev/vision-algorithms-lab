# import numpy as np
# import cv2
# print(cv2.__version__)
# def correct_spherical_warp(img, camera_matrix, rotation_matrix=None):
#     """正确的球面投影实现（反向映射）"""
#     h, w = img.shape[:2]
#     fx, fy = camera_matrix[0, 0], camera_matrix[1, 1]
#     cx, cy = camera_matrix[0, 2], camera_matrix[1, 2]
#
#     # 目标球面尺寸（根据视野计算）
#     fov = np.radians(120)  # 120度视野
#     out_width = int(2 * fx * np.tan(fov / 2))
#     out_height = int(2 * fy * np.tan(fov / 2) * (h / w))
#
#     # 创建目标球面坐标网格
#     theta = np.linspace(-fov / 2, fov / 2, out_width)
#     phi = np.linspace(-fov / 2 * h / w, fov / 2 * h / w, out_height)
#     theta_grid, phi_grid = np.meshgrid(theta, phi)
#
#     # 关键：反向计算原图坐标
#     # 球面坐标 → 3D单位向量
#     x = np.cos(phi_grid) * np.sin(theta_grid)
#     y = np.sin(phi_grid)
#     z = np.cos(phi_grid) * np.cos(theta_grid)
#
#     # 应用旋转（如果有多相机位姿）
#     if rotation_matrix is not None:
#         # 应用旋转矩阵...
#         pass
#
#     # 3D点投影回原图平面
#     u_norm = x / z  # 归一化坐标
#     v_norm = y / z
#
#     u = u_norm * fx + cx  # 像素坐标
#     v = v_norm * fy + cy
#
#     # 使用remap进行反向映射
#     map_x = np.clip(u, 0, w - 1).astype(np.float32)
#     map_y = np.clip(v, 0, h - 1).astype(np.float32)
#
#     return cv2.remap(img, map_x, map_y, cv2.INTER_LINEAR)


import numpy as np
import cv2


def spherical_warp(image, R, f, cx=None, cy=None, s=1000):
    """
    将图像映射到球面坐标系
    :param image: 输入图像 (H, W, C)
    :param R: 旋转矩阵 (3x3)，当前相机相对于中心相机的旋转
    :param f: 相机焦距 (假设fx=fy=f)
    :param cx: 主点x坐标 (默认图像中心)
    :param cy: 主点y坐标 (默认图像中心)
    :param s: 球面投影缩放因子 (控制输出图像大小)
    :return: 球面映射后的图像
    """
    H, W = image.shape[:2]
    # 初始化主点坐标（默认图像中心）
    cx = W // 2 if cx is None else cx
    cy = H // 2 if cy is None else cy

    # 1. 创建输出球面图像（空白画布）
    # 球面坐标范围估算（u' ∈ [-sπ, sπ], v' ∈ [0, 2sπ]，简化为正方形）
    out_h, out_w = int(2 * s * np.pi), int(2 * s * np.pi)
    warped = np.zeros((out_h, out_w, 3), dtype=np.uint8)

    # 2. 反向投影：遍历球面图像每个像素，计算对应原图坐标
    for v_prime in range(out_h):
        for u_prime in range(out_w):
            # 2.1 球面坐标 (u', v') 转中心相机坐标系 (X', Y', Z')
            # 公式参考：球面坐标到直角坐标转换
            theta = np.pi - v_prime / s  # 极角
            phi = u_prime / s  # 方位角
            X_prime = np.sin(theta) * np.sin(phi)
            Y_prime = np.cos(theta)
            Z_prime = np.sin(theta) * np.cos(phi)

            # 2.2 中心相机坐标系转当前相机坐标系（旋转逆变换）
            # 向量 [X'/Z', Y'/Z', 1] 转换（利用旋转矩阵逆=转置）
            coord = np.array([X_prime / Z_prime, Y_prime / Z_prime, 1.0]) if Z_prime != 0 else np.array([0, 0, 1.0])
            xyz = R.T @ coord  # R逆 = R转置（正交矩阵性质）

            # 2.3 相机坐标系转图像像素坐标（内参投影）
            x, y, z = xyz
            u = f * (x / z) + cx  # 像素x坐标
            v = f * (y / z) + cy  # 像素y坐标

            # 2.4 双线性插值获取像素值（边界检查）
            if 1 <= u < W - 1 and 1 <= v < H - 1:
                # 整数/小数部分拆分
                u0, v0 = int(u), int(v)
                du, dv = u - u0, v - v0
                # 双线性插值公式
                val = (1 - du) * (1 - dv) * image[v0, u0] + \
                      du * (1 - dv) * image[v0, u0 + 1] + \
                      (1 - du) * dv * image[v0 + 1, u0] + \
                      du * dv * image[v0 + 1, u0 + 1]
                warped[v_prime, u_prime] = val.astype(np.uint8)

    return warped

if __name__ == "__main__":
    # 读取输入图像
    img = cv2.imread(r"C:Users\23506\Desktop\26.png")  # 替换为你的图像路径

    # 示例参数
    R = np.eye(3)  # 旋转矩阵（单位矩阵表示无旋转）
    f = 800  # 焦距（根据实际相机参数调整）

    # 执行球面映射
    spherical_img = spherical_warp(img, R, f)

    # 显示结果
    cv2.imshow("Spherical Warp", spherical_img)
    cv2.waitKey(0)
    cv2.destroyAllWindows()