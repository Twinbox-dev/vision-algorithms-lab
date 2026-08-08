import numpy as np
import cv2

def homography_to_rotation(H, K1, K2):
    """
    从单应性矩阵 H 估计相机相对旋转矩阵 R
    :param H: 单应性矩阵，形状为 (3, 3)
    :param K1: 第一张图像的内参矩阵，形状为 (3, 3)
    :param K2: 第二张图像的内参矩阵，形状为 (3, 3)
    :return: 相对旋转矩阵 R，形状为 (3, 3)
    """
    # 计算内参矩阵的逆
    K1_inv = np.linalg.inv(K1)
    K2_inv = np.linalg.inv(K2)
    # 推导旋转矩阵
    R = K1_inv @ H @ K2
    # 将旋转矩阵转换为旋转向量，再转换回旋转矩阵（去除尺度信息，确保为正交矩阵）
    rvec, _ = cv2.Rodrigues(R)
    R, _ = cv2.Rodrigues(rvec)
    return R

# 单应性矩阵H
H = np.array([
    [7.05066603e-01, 9.98719480e-03, 2.43904133e+02],
    [-1.71910993e-01, 9.10846532e-01, 3.75289837e+01],
    [-4.95496523e-04, 3.54358400e-06, 1.00000000e+00]
], dtype=np.float64)
# 内参矩阵
K = np.array([
    [800, 0, 350],
    [0, 800, 290],
    [0, 0, 1]
])
K1 = K
K2 = K  # 若两张图像内参相同

# 调用函数计算旋转矩阵
R = homography_to_rotation(H, K1, K2)
print("估计的相对旋转矩阵 R:\n", R)
print(f"行列式: {np.linalg.det(R):.6f}. 应该近似等于1")
print(f"是否正交: {np.allclose(R @ R.T, np.eye(3))}")
print(f"R = [{R[0][0]} {R[0][1]} {R[0][2]}; {R[1][0]} {R[1][1]} {R[1][2]}; {R[2][0]} {R[2][1]} {R[2][2]}];")





