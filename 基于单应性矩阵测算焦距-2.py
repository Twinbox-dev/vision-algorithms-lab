import cv2
import numpy as np
from typing import Tuple, List, Optional


class DualFocalEstimator:
    """考虑fx和fy区别的双焦距估计算法"""

    def __init__(self):
        self.fx_history = []
        self.fy_history = []
        self.rotation_history = []

    def estimate_camera_parameters(self, H: np.ndarray, img_size: Tuple[int, int]) -> Tuple[float, float, np.ndarray]:
        """
        估计双焦距和旋转矩阵
        """
        print("=== 双焦距估计算法 ===")
        print(f"输入单应性矩阵 H:")
        print(H)
        print(f"图像尺寸: {img_size}")

        # 1. 归一化单应性矩阵
        H_normalized = self._normalize_homography(H, img_size)

        # 2. 估计双焦距
        fx_candidates = []
        fy_candidates = []
        rotation_candidates = []

        # 方法1：基于零倾斜约束的估计
        fx1, fy1, R1 = self._estimate_from_zero_skew(H_normalized, img_size)
        if self._is_valid_focal(fx1) and self._is_valid_focal(fy1):
            fx_candidates.append(fx1)
            fy_candidates.append(fy1)
            rotation_candidates.append(R1)
            print(f"零倾斜约束估计: fx={fx1:.1f}, fy={fy1:.1f}")

        # 方法2：基于纵横比约束的估计
        fx2, fy2, R2 = self._estimate_from_aspect_ratio(H_normalized, img_size)
        if self._is_valid_focal(fx2) and self._is_valid_focal(fy2):
            fx_candidates.append(fx2)
            fy_candidates.append(fy2)
            rotation_candidates.append(R2)
            print(f"纵横比约束估计: fx={fx2:.1f}, fy={fy2:.1f}")

        # 方法3：基于主点约束的估计
        fx3, fy3, R3 = self._estimate_from_principal_point(H_normalized, img_size)
        if self._is_valid_focal(fx3) and self._is_valid_focal(fy3):
            fx_candidates.append(fx3)
            fy_candidates.append(fy3)
            rotation_candidates.append(R3)
            print(f"主点约束估计: fx={fx3:.1f}, fy={fy3:.1f}")

        # 3. 选择最佳估计
        if fx_candidates and fy_candidates:
            fx_estimate = np.median(fx_candidates)
            fy_estimate = np.median(fy_candidates)
            idx = np.argmin(np.abs(np.array(fx_candidates) - fx_estimate))
            R_estimate = rotation_candidates[idx]
        else:
            # 使用图像尺寸启发式估计
            h, w = img_size
            fx_estimate = w * 0.8
            fy_estimate = h * 0.8
            R_estimate = np.eye(3)
            print("使用启发式估计焦距")

        print(f"\n初始估计: fx={fx_estimate:.1f}, fy={fy_estimate:.1f}")

        # 4. 捆绑调整优化
        fx_optimized, fy_optimized, R_optimized = self._bundle_adjustment(
            H, fx_estimate, fy_estimate, R_estimate, img_size
        )

        print(f"优化后: fx={fx_optimized:.1f}, fy={fy_optimized:.1f}")
        print("优化后旋转矩阵 R:")
        print(R_optimized)

        return fx_optimized, fy_optimized, R_optimized

    def _estimate_from_zero_skew(self, H: np.ndarray, img_size: Tuple[int, int]) -> Tuple[float, float, np.ndarray]:
        """
        基于零倾斜约束的估计（假设相机没有倾斜）
        """
        h, w = img_size
        cx, cy = w / 2, h / 2

        # 提取矩阵元素
        h11, h12, h13 = H[0, 0], H[0, 1], H[0, 2]
        h21, h22, h23 = H[1, 0], H[1, 1], H[1, 2]
        h31, h32, h33 = H[2, 0], H[2, 1], H[2, 2]

        # 零倾斜约束：h11*h31 + h21*h32 = 0
        # 和：h12*h32 + h22*h32 = 0

        # 构建方程组
        A = np.array([
            [h11, h21],
            [h12, h22]
        ])

        b = np.array([
            -h31 * h32,
            -h32 ** 2
        ])

        try:
            # 解方程组
            x = np.linalg.lstsq(A, b, rcond=None)[0]
            fx_sq = x[0]
            fy_sq = x[1]

            if fx_sq > 0 and fy_sq > 0:
                fx = np.sqrt(fx_sq)
                fy = np.sqrt(fy_sq)

                # 构建相机矩阵并计算旋转
                K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
                R = self._compute_rotation(H, K)

                return fx, fy, R
        except:
            pass

        return -1, -1, np.eye(3)

    def _estimate_from_aspect_ratio(self, H: np.ndarray, img_size: Tuple[int, int]) -> Tuple[float, float, np.ndarray]:
        """
        基于纵横比约束的估计（假设fx和fy成比例）
        """
        h, w = img_size
        cx, cy = w / 2, h / 2

        # 假设纵横比已知或可估计
        # 通常fx/fy ≈ 1.0（正方形像素）或 ≈ w/h（图像纵横比）
        aspect_ratio = w / h  # 假设fx/fy = 图像宽高比

        # 使用SVD方法估计平均焦距，然后分解为fx和fy
        try:
            U, S, Vt = np.linalg.svd(H)
            if S[1] > 1e-6:
                # 估计平均焦距
                focal_avg = (w + h) / 2 * (S[1] / S[0])

                # 分解为fx和fy
                fx = focal_avg * np.sqrt(aspect_ratio)
                fy = focal_avg / np.sqrt(aspect_ratio)

                # 构建相机矩阵并计算旋转
                K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
                R = self._compute_rotation(H, K)

                return fx, fy, R
        except:
            pass

        return -1, -1, np.eye(3)

    def _estimate_from_principal_point(self, H: np.ndarray, img_size: Tuple[int, int]) -> Tuple[
        float, float, np.ndarray]:
        """
        基于主点约束的估计（假设主点在图像中心）
        """
        h, w = img_size
        cx, cy = w / 2, h / 2

        # 提取矩阵元素
        h11, h12, h13 = H[0, 0], H[0, 1], H[0, 2]
        h21, h22, h23 = H[1, 0], H[1, 1], H[1, 2]
        h31, h32, h33 = H[2, 0], H[2, 1], H[2, 2]

        # 构建约束方程
        # 对于主点在图像中心的情况，有：
        # h13 = fx * (r11*cx + r12*cy + r13) - cx*(r31*cx + r32*cy + r33)
        # h23 = fy * (r21*cx + r22*cy + r23) - cy*(r31*cx + r32*cy + r33)

        # 简化：使用数值优化方法
        def objective_function(params):
            fx, fy = params
            K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])
            R = self._compute_rotation(H, K)
            error = self._compute_reprojection_error(H, fx, fy, R, img_size)
            return error

        # 在合理范围内搜索
        min_focal = 100
        max_focal = 5000
        best_error = float('inf')
        best_fx, best_fy = -1, -1
        best_R = np.eye(3)

        # 网格搜索
        for fx in np.linspace(min_focal, max_focal, 20):
            for fy in np.linspace(min_focal, max_focal, 20):
                error = objective_function([fx, fy])
                if error < best_error:
                    best_error = error
                    best_fx, best_fy = fx, fy
                    K = np.array([[best_fx, 0, cx], [0, best_fy, cy], [0, 0, 1]])
                    best_R = self._compute_rotation(H, K)

        if best_fx > 0 and best_fy > 0:
            return best_fx, best_fy, best_R

        return -1, -1, np.eye(3)

    def _compute_rotation(self, H: np.ndarray, K: np.ndarray) -> np.ndarray:
        """从单应性矩阵和相机内参计算旋转矩阵"""
        try:
            K_inv = np.linalg.inv(K)
            R = K_inv @ H @ K

            # 正交化
            U, S, Vt = np.linalg.svd(R)
            R_ortho = U @ Vt

            # 确保行列式为+1
            if np.linalg.det(R_ortho) < 0:
                R_ortho = -R_ortho

            return R_ortho
        except:
            return np.eye(3)

    def _bundle_adjustment(self, H: np.ndarray, fx_init: float, fy_init: float,
                           R_init: np.ndarray, img_size: Tuple[int, int]) -> Tuple[float, float, np.ndarray]:
        """
        双焦距捆绑调整优化
        """
        print("\n=== 双焦距捆绑调整 ===")

        h, w = img_size
        cx, cy = w / 2, h / 2

        best_fx = fx_init
        best_fy = fy_init
        best_R = R_init
        best_error = self._compute_reprojection_error(H, fx_init, fy_init, R_init, img_size)

        print(f"初始误差: {best_error:.3f}")

        # 优化策略：先优化fx/fy比例，再优化绝对值
        aspect_ratio = fx_init / fy_init

        # 优化比例
        aspect_ratios = np.linspace(aspect_ratio * 0.8, aspect_ratio * 1.2, 10)
        focal_magnitudes = np.linspace((fx_init + fy_init) / 2 * 0.7, (fx_init + fy_init) / 2 * 1.3, 10)

        for ar in aspect_ratios:
            for fm in focal_magnitudes:
                fx_candidate = fm * np.sqrt(ar)
                fy_candidate = fm / np.sqrt(ar)

                R_candidate = self._compute_rotation(H, np.array([[fx_candidate, 0, cx],
                                                                  [0, fy_candidate, cy],
                                                                  [0, 0, 1]]))
                error = self._compute_reprojection_error(H, fx_candidate, fy_candidate, R_candidate, img_size)

                if error < best_error:
                    best_error = error
                    best_fx = fx_candidate
                    best_fy = fy_candidate
                    best_R = R_candidate

        print(f"优化后误差: {best_error:.3f}")

        return best_fx, best_fy, best_R

    def _compute_reprojection_error(self, H: np.ndarray, fx: float, fy: float,
                                    R: np.ndarray, img_size: Tuple[int, int]) -> float:
        """计算重投影误差（考虑双焦距）"""
        h, w = img_size
        cx, cy = w / 2, h / 2

        # 构建相机矩阵
        K = np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]])

        # 测试点
        test_points = np.array([
            [0, 0, 1], [w - 1, 0, 1], [0, h - 1, 1], [w - 1, h - 1, 1],
            [w / 4, h / 4, 1], [3 * w / 4, 3 * h / 4, 1]
        ]).T

        try:
            # 计算两种投影
            projected1 = K @ R @ np.linalg.inv(K) @ test_points
            projected1 = projected1 / projected1[2, :]

            projected2 = H @ test_points
            projected2 = projected2 / projected2[2, :]

            # 计算误差
            errors = np.sqrt(np.sum((projected1[:2, :] - projected2[:2, :]) ** 2, axis=0))
            return np.median(errors)
        except:
            return float('inf')

    def _is_valid_focal(self, focal: float) -> bool:
        """检查焦距是否有效"""
        return focal > 100 and focal < 10000

    def _normalize_homography(self, H: np.ndarray, img_size: Tuple[int, int]) -> np.ndarray:
        """归一化单应性矩阵"""
        h, w = img_size
        T = np.array([[2.0 / w, 0, -1], [0, 2.0 / h, -1], [0, 0, 1]])
        T_inv = np.array([[w / 2.0, 0, w / 2.0], [0, h / 2.0, h / 2.0], [0, 0, 1]])
        H_norm = T @ H @ T_inv
        if abs(H_norm[2, 2]) > 1e-6:
            H_norm /= H_norm[2, 2]
        return H_norm


# 测试代码
if __name__ == "__main__":
    # 使用您提供的单应性矩阵
    H = np.array([
        [7.05066603e-01, 9.98719480e-03, 2.43904133e+02],
        [-1.71910993e-01, 9.10846532e-01, 3.75289837e+01],
        [-4.95496523e-04, 3.54358400e-06, 1.00000000e+00]
    ], dtype=np.float64)
    H = np.array([[ 5.20704109e-01,  4.66001263e-03,  7.08907928e+02],[-1.17396758e-01,  8.32139646e-01,  1.04320196e+02],[-2.44251828e-04,  4.72555539e-06,  1.00000000e+00]],dtype=np.float64)

    # 图像尺寸
    img_size = (1080, 1920)  # 高度, 宽度

    # 运行双焦距估计
    estimator = DualFocalEstimator()
    fx, fy, R = estimator.estimate_camera_parameters(H, img_size)

    print("\n=== 最终结果 ===")
    print(f"估计焦距: fx={fx:.1f}, fy={fy:.1f}")
    print(f"焦距比例: fx/fy={fx / fy:.3f}")
    print(f"图像宽高比: {img_size[1] / img_size[0]:.3f}")
    print("旋转矩阵 R:")
    print(R)
    print(f"R = [{R[0][0]} {R[0][1]} {R[0][2]}; {R[1][0]} {R[1][1]} {R[1][2]}; {R[2][0]} {R[2][1]} {R[2][2]}];")


    # 计算旋转角度
    rvec, _ = cv2.Rodrigues(R)
    angle = np.linalg.norm(rvec) * 180 / np.pi
    print(f"旋转角度: {angle:.2f}°")