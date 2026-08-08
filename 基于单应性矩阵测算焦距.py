import cv2
import numpy as np
from typing import Tuple, List, Optional


class RobustFocalEstimator:
    """改进的稳健焦距估计算法"""

    def __init__(self):
        self.focal_history = []
        self.rotation_history = []

    def estimate_camera_parameters(self, H: np.ndarray, img_size: Tuple[int, int]) -> Tuple[float, np.ndarray]:
        """
        稳健的焦距和旋转矩阵估计
        """
        print("=== 稳健焦距估计算法 ===")
        print(f"输入单应性矩阵 H:")
        print(H)
        print(f"图像尺寸: {img_size}")

        # 1. 首先对单应性矩阵进行归一化处理
        H_normalized = self._normalize_homography(H, img_size)
        print(f"归一化后的 H:")
        print(H_normalized)

        # 2. 使用更稳健的估计方法
        focals = []
        rotations = []

        # 方法1：基于奇异值分解的估计
        f1, R1 = self._estimate_from_svd(H_normalized, img_size)
        if self._is_valid_focal(f1):
            focals.append(f1)
            rotations.append(R1)
            print(f"SVD方法估计焦距: {f1:.1f}")

        # 方法2：基于代数约束的估计
        f2, R2 = self._estimate_from_algebraic_constraints(H_normalized, img_size)
        if self._is_valid_focal(f2):
            focals.append(f2)
            rotations.append(R2)
            print(f"代数约束估计焦距: {f2:.1f}")

        # 方法3：基于几何约束的估计
        f3, R3 = self._estimate_from_geometric_constraints(H_normalized, img_size)
        if self._is_valid_focal(f3):
            focals.append(f3)
            rotations.append(R3)
            print(f"几何约束估计焦距: {f3:.1f}")

        # 3. 选择最佳估计
        if focals:
            # 使用加权平均（更靠近中值的权重更大）
            focals_arr = np.array(focals)
            median_focal = np.median(focals_arr)
            weights = 1.0 / (1.0 + np.abs(focals_arr - median_focal))
            weights /= np.sum(weights)

            focal_estimate = np.sum(focals_arr * weights)
            idx = np.argmin(np.abs(focals_arr - focal_estimate))
            R_estimate = rotations[idx]
        else:
            # 使用图像尺寸启发式估计
            h, w = img_size
            focal_estimate = (w + h) / 2
            R_estimate = np.eye(3)
            print("使用启发式估计焦距")

        print(f"\n初始焦距估计: {focal_estimate:.1f}")

        # 4. 稳健的捆绑调整优化
        focal_optimized, R_optimized = self._robust_bundle_adjustment(H, focal_estimate, R_estimate, img_size)

        print(f"优化后焦距: {focal_optimized:.1f}")
        print("优化后旋转矩阵 R:")
        print(R_optimized)

        # 验证结果
        error = self._compute_reprojection_error(H, focal_optimized, R_optimized, img_size)
        print(f"最终重投影误差: {error:.3f}")

        return focal_optimized, R_optimized

    def _normalize_homography(self, H: np.ndarray, img_size: Tuple[int, int]) -> np.ndarray:
        """
        归一化单应性矩阵以提高数值稳定性
        """
        h, w = img_size

        # 构建归一化矩阵
        T = np.array([
            [2.0 / w, 0, -1],
            [0, 2.0 / h, -1],
            [0, 0, 1]
        ])

        T_inv = np.array([
            [w / 2.0, 0, w / 2.0],
            [0, h / 2.0, h / 2.0],
            [0, 0, 1]
        ])

        # 归一化：H_norm = T * H * T_inv
        H_norm = T @ H @ T_inv

        # 确保H_norm[2,2] = 1
        if abs(H_norm[2, 2]) > 1e-6:
            H_norm /= H_norm[2, 2]

        return H_norm

    def _estimate_from_svd(self, H: np.ndarray, img_size: Tuple[int, int]) -> Tuple[float, np.ndarray]:
        """
        基于奇异值分解的稳健估计
        """
        try:
            # 对H进行SVD分解
            U, S, Vt = np.linalg.svd(H)

            # 检查奇异值条件
            if S[1] > 1e-6 and S[0] > 1e-6:
                # 更稳健的焦距估计公式
                ratio = S[1] / S[0]
                if 0.1 < ratio < 10.0:  # 合理的奇异值比例
                    h, w = img_size
                    focal = (w + h) / 2 * ratio

                    # 计算旋转矩阵
                    R = self._compute_rotation_from_focal(H, focal, img_size)
                    return focal, R
        except:
            pass

        return -1, np.eye(3)

    def _estimate_from_algebraic_constraints(self, H: np.ndarray, img_size: Tuple[int, int]) -> Tuple[
        float, np.ndarray]:
        """
        基于代数约束的稳健估计
        """
        h, w = img_size
        cx, cy = w / 2, h / 2

        # 提取矩阵元素
        h11, h12, h13 = H[0, 0], H[0, 1], H[0, 2]
        h21, h22, h23 = H[1, 0], H[1, 1], H[1, 2]
        h31, h32, h33 = H[2, 0], H[2, 1], H[2, 2]

        # 构建线性方程组 Ax = b
        A = []
        b = []

        # 约束1：h11*h12 + h21*h22 + h31*h32 = 0
        if abs(h11 * h12 + h21 * h22 + h31 * h32) > 1e-6:
            A.append([h11 * h12 + h21 * h22, h31 * h32])
            b.append(-(h11 * h32 + h12 * h31 + h21 * h32 + h22 * h31))

        # 约束2：h11^2 + h21^2 + h31^2 = h12^2 + h22^2 + h32^2
        A.append([h11 ** 2 + h21 ** 2 - h12 ** 2 - h22 ** 2, 0])
        b.append(h32 ** 2 - h31 ** 2)

        if len(A) >= 1:
            try:
                A_mat = np.array(A)
                b_vec = np.array(b)

                # 使用最小二乘法求解
                x = np.linalg.lstsq(A_mat, b_vec, rcond=None)[0]

                if len(x) >= 1 and x[0] > 0:
                    focal = np.sqrt(x[0])
                    if self._is_valid_focal(focal):
                        R = self._compute_rotation_from_focal(H, focal, img_size)
                        return focal, R
            except:
                pass

        return -1, np.eye(3)

    def _estimate_from_geometric_constraints(self, H: np.ndarray, img_size: Tuple[int, int]) -> Tuple[
        float, np.ndarray]:
        """
        基于几何约束的估计
        """
        h, w = img_size

        # 使用图像对角线长度作为焦距的合理范围参考
        diag = np.sqrt(w ** 2 + h ** 2)
        min_focal = diag * 0.3
        max_focal = diag * 3.0

        # 在合理范围内搜索最佳焦距
        best_focal = -1
        best_error = float('inf')
        best_R = np.eye(3)

        # 测试多个候选焦距
        test_focals = np.linspace(min_focal, max_focal, 50)
        for focal in test_focals:
            R = self._compute_rotation_from_focal(H, focal, img_size)
            error = self._compute_reprojection_error(H, focal, R, img_size)

            if error < best_error:
                best_error = error
                best_focal = focal
                best_R = R

        if best_focal > 0:
            return best_focal, best_R

        return -1, np.eye(3)

    def _is_valid_focal(self, focal: float) -> bool:
        """检查焦距是否在合理范围内"""
        if focal <= 0:
            return False

        # 焦距应该在100到10000像素之间（合理范围）
        return 100 <= focal <= 10000

    def _compute_rotation_from_focal(self, H: np.ndarray, focal: float, img_size: Tuple[int, int]) -> np.ndarray:
        """从焦距计算旋转矩阵"""
        h, w = img_size
        cx, cy = w / 2, h / 2

        # 构建相机内参矩阵
        K = np.array([
            [focal, 0, cx],
            [0, focal, cy],
            [0, 0, 1]
        ])

        try:
            # 计算旋转矩阵：R = K^-1 * H * K
            K_inv = np.linalg.inv(K)
            R = K_inv @ H @ K

            # 使用更稳健的正交化方法
            U, S, Vt = np.linalg.svd(R)
            R_ortho = U @ Vt

            # 确保行列式为+1（右手坐标系）
            if np.linalg.det(R_ortho) < 0:
                R_ortho = -R_ortho

            return R_ortho
        except:
            return np.eye(3)

    def _robust_bundle_adjustment(self, H: np.ndarray, focal_init: float, R_init: np.ndarray,
                                  img_size: Tuple[int, int]) -> Tuple[float, np.ndarray]:
        """
        稳健的捆绑调整优化
        """
        print("\n=== 稳健捆绑调整 ===")

        h, w = img_size
        diag = np.sqrt(w ** 2 + h ** 2)

        # 定义合理的焦距搜索范围
        min_focal = max(100, focal_init * 0.5)
        max_focal = min(10000, focal_init * 2.0)

        best_focal = focal_init
        best_R = R_init
        best_error = self._compute_reprojection_error(H, focal_init, R_init, img_size)

        print(f"初始误差: {best_error:.3f}")
        print(f"搜索范围: [{min_focal:.1f}, {max_focal:.1f}]")

        # 使用更精细的搜索策略
        n_iterations = 20
        focal_range = np.linspace(min_focal, max_focal, n_iterations)

        for i, focal_candidate in enumerate(focal_range):
            R_candidate = self._compute_rotation_from_focal(H, focal_candidate, img_size)
            error = self._compute_reprojection_error(H, focal_candidate, R_candidate, img_size)

            if error < best_error:
                best_error = error
                best_focal = focal_candidate
                best_R = R_candidate

            if i % 5 == 0:
                print(f"迭代 {i:2d}: 焦距={focal_candidate:6.1f}, 误差={error:8.3f}")

        print(f"最佳结果: 焦距={best_focal:.1f}, 误差={best_error:.3f}")

        return best_focal, best_R

    def _compute_reprojection_error(self, H: np.ndarray, focal: float, R: np.ndarray,
                                    img_size: Tuple[int, int]) -> float:
        """计算重投影误差"""
        h, w = img_size
        cx, cy = w / 2, h / 2

        # 构建测试点（图像特征点位置）
        test_points = np.array([
            [0, 0, 1],  # 左上
            [w - 1, 0, 1],  # 右上
            [0, h - 1, 1],  # 左下
            [w - 1, h - 1, 1],  # 右下
            [w / 4, h / 4, 1],  # 四分之一点
            [3 * w / 4, 3 * h / 4, 1]  # 四分之三点
        ]).T

        # 构建相机矩阵
        K = np.array([[focal, 0, cx], [0, focal, cy], [0, 0, 1]])

        try:
            # 计算两种投影方式
            projected1 = K @ R @ np.linalg.inv(K) @ test_points
            projected1 = projected1 / projected1[2, :]  # 齐次坐标归一化

            projected2 = H @ test_points
            projected2 = projected2 / projected2[2, :]  # 齐次坐标归一化

            # 计算误差（排除异常点）
            errors = np.sqrt(np.sum((projected1[:2, :] - projected2[:2, :]) ** 2, axis=0))

            # 使用中值误差（对异常点更稳健）
            return np.median(errors)
        except:
            return float('inf')


# 测试代码
if __name__ == "__main__":
    # 使用您提供的单应性矩阵
    H = np.array([
        [3.83540526e-01, 2.32127112e-01, 7.42640488e+02],
        [-1.87395011e-01, 9.23158775e-01, 8.91499689e+01],
        [-3.39503982e-04, 1.74668725e-04, 1.00000000e+00]
    ], dtype=np.float64)
    H = np.array([[ 5.20704109e-01,  4.66001263e-03,  7.08907928e+02],[-1.17396758e-01,  8.32139646e-01,  1.04320196e+02],[-2.44251828e-04,  4.72555539e-06,  1.00000000e+00]],dtype=np.float64)

    # H = np.array([
    #     [7.05066603e-01, 9.98719480e-03, 2.43904133e+02],
    #     [-1.71910993e-01, 9.10846532e-01, 3.75289837e+01],
    #     [-4.95496523e-04, 3.54358400e-06, 1.00000000e+00]
    # ], dtype=np.float64)

    # 图像尺寸（根据您的数据）
    img_size = (1080, 1920)  # 高度, 宽度

    # 创建估计器并运行
    estimator = RobustFocalEstimator()
    focal, R = estimator.estimate_camera_parameters(H, img_size)

    print("\n=== 最终结果 ===")
    print(f"估计焦距: {focal:.1f} 像素")
    print("估计旋转矩阵:")
    print(R)

    # 计算旋转角度
    rvec, _ = cv2.Rodrigues(R)
    angle = np.linalg.norm(rvec) * 180 / np.pi
    print(f"旋转角度: {angle:.2f}°")