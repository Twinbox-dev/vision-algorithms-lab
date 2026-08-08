import cv2
import numpy as np

def select_best_solution(rotations, translations, normals, points1=None, points2=None, K1=None, K2=None):
    """
    【替换为】更高级的解选择策略
    """
    if len(rotations) == 1:
        return rotations[0]  # 如果只有一个解，直接返回

    best_solution = None
    best_score = float('inf')

    for i, (R, t, n) in enumerate(zip(rotations, translations, normals)):
        score = 0

        # 1. 检查旋转矩阵的正交性
        ortho_error = np.linalg.norm(R @ R.T - np.eye(3))
        score += ortho_error * 10

        # 2. 检查行列式（应该接近1）
        det_error = abs(np.linalg.det(R) - 1.0)
        score += det_error * 100

        # 3. 如果有匹配点，计算重投影误差
        if points1 is not None and points2 is not None and K1 is not None and K2 is not None:
            reproj_error = calculate_reprojection_error(R, points1, points2, K1, K2)
            score += reproj_error

        # 4. 检查法向量的合理性
        if np.linalg.norm(n) > 0:  # 非法向量
            n_normalized = n / np.linalg.norm(n)
            # 法向量不应该与光轴平行度太高
            z_axis = np.array([0, 0, 1])
            angle = np.arccos(np.clip(np.dot(n_normalized, z_axis), -1, 1))
            if abs(angle) < np.pi / 6:  # 小于30度
                score += 1000

        print(f"解 {i}: 得分 = {score:.4f}, 正交误差 = {ortho_error:.6f}, 行列式误差 = {det_error:.6f}")

        if score < best_score:
            best_score = score
            best_solution = R

    print(f"选择解 {i}，得分: {best_score:.4f}")
    return best_solution

def opencv_style_homography_decomposition(H, K1, K2, points1=None, points2=None):
    """
    完整的单应性矩阵分解实现
    :param H: 单应性矩阵 (3, 3)
    :param K1: 第一个相机的内参矩阵
    :param K2: 第二个相机的内参矩阵
    :param points1, points2: 可选的匹配点（用于更精确的解选择）
    """
    try:
        # 1. 归一化单应性矩阵
        H_normalized = np.linalg.inv(K1) @ H @ K2

        # 2. 进行单应性矩阵分解
        num_solutions, rotations, translations, normals = cv2.decomposeHomographyMat(
            H_normalized, np.eye(3)  # 使用单位矩阵因为已经归一化
        )

        print(f"找到 {num_solutions} 个可能的解")

        # 3. 选择最佳解
        if num_solutions > 0:
            best_rotation = select_best_solution(rotations, translations, normals, points1, points2, K1, K2)
            return best_rotation
        else:
            raise ValueError("未找到有效的解")

    except Exception as e:
        print(f"单应性分解失败: {e}")
        # 回退到简单方法
        return homography_to_rotation_fallback(H, K1, K2)

def homography_to_rotation_fallback(H, K1, K2):
    """回退方法"""
    R_approx = np.linalg.inv(K1) @ H @ K2
    rvec, _ = cv2.Rodrigues(R_approx)
    R, _ = cv2.Rodrigues(rvec)
    return R

def calculate_reprojection_error(R, points1, points2, K1, K2):
    """计算重投影误差（用于更精确的解选择）"""
    if points1 is None or points2 is None:
        return float('inf')

    # 将points2转换到points1的坐标系
    projected_points = cv2.perspectiveTransform(
        points2.reshape(-1, 1, 2), K1 @ R @ np.linalg.inv(K2)
    ).reshape(-1, 2)

    # 计算误差
    errors = np.linalg.norm(points1 - projected_points, axis=1)
    return np.mean(errors)

# 使用示例（带匹配点数据）
if __name__ == "__main__":
    # 您的单应性矩阵和内参
    H = np.array([
        [7.05066603e-01, 9.98719480e-03, 2.43904133e+02],
        [-1.71910993e-01, 9.10846532e-01, 3.75289837e+01],
        [-4.95496523e-04, 3.54358400e-06, 1.00000000e+00]
    ], dtype=np.float64)

    K = np.array([
        [800, 0, 350],
        [0, 800, 290],
        [0, 0, 1]
    ])

    # 如果有匹配点，可以这样传入（示例数据）
    # points1 = np.array([[100, 200], [150, 250], [200, 300]], dtype=np.float32)
    # points2 = np.array([[110, 210], [160, 260], [210, 310]], dtype=np.float32)
    # R = opencv_style_homography_decomposition(H, K, K, points1, points2)

    # 调用函数（不带匹配点）
    R = opencv_style_homography_decomposition(H, K, K)
    print("计算出的旋转矩阵:")
    print(R)

    # 验证旋转矩阵的性质
    print(f"行列式: {np.linalg.det(R):.6f}")  # 应该近似等于1
    print(f"是否正交: {np.allclose(R @ R.T, np.eye(3))}")
    print(f"[{R[0][0]} {R[0][1]} {R[0][2]}; {R[1][0]} {R[1][1]} {R[1][2]}; {R[2][0]} {R[2][1]} {R[2][2]}]")
