import cv2
import numpy as np
import time
import matplotlib.pyplot as plt

"""
相机的内参矩阵将会贯穿始终,必须十分精确。宽高可以通过读取每个过程的图片获得,而相机的焦距必须测算出来
"""


# ==============================================[畸变矫正]==========================================

'''
# 能够正确显示视频之后拍照,然后使用此代码生成畸变矫正映射表(可读文件和比特流文件)  !!注:输入的图片最好是1280x720的或宽高成该比例

image = cv2.imread(r"__Data__\\FPGA全景会议相机\\distorted_picture.png")
cv2.resize(image, (1280,720), interpolation=cv2.INTER_LINEAR)
width, height = image.shape[1], image.shape[0]
camera_matrix = np.array([[800, 0, width//2], [0, 800, height//2], [0, 0, 1]])  # 相机内参矩阵
cv2.createTrackbar("k1", "Video censored",0, 150, lambda x: None)
cv2.createTrackbar("k2", "Video censored",0, 100, lambda x: None)
while True:
    k1 = cv2.getTrackbarPos("k1", "Video censored") / 100
    k2 = cv2.getTrackbarPos("k2", "Video censored") / 100
    dist_coeffs = np.array([-k1, -k2, 0, 0, 0])  # k1, k2, p1, p2, k3 畸变系数
    cv2.undistort(image, camera_matrix, dist_coeffs, None, camera_matrix)
    cv2.imshow("Video censored", image)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

# 相机内参解包
fx, fy = camera_matrix[0, 0], camera_matrix[1, 1]
cx, cy = camera_matrix[0, 2], camera_matrix[1, 2]
k1, k2, p1, p2, k3 = dist_coeffs

# 生成目标图像（无畸变）的像素坐标网格。u存储列索引，v存储行索引,
# 每个元素代表对应像素的x坐标和y坐标,故u,v的形状均为(height, width)
u, v = np.meshgrid(np.arange(width), np.arange(height))

""" 步骤1: 将目标图像像素坐标转换到归一化平面 """
x_norm = (u - cx) / fx
y_norm = (v - cy) / fy

""" 步骤2: 在归一化坐标系应用畸变模型，找到对应原始图像的归一化坐标 """
r2 = x_norm ** 2 + y_norm ** 2
r4 = r2 * r2
r6 = r4 * r2  # 高次项,如果需要精调可选

# 径向畸变因子
radial_distortion = 1 + k1 * r2 + k2 * r4 + k3 * r6
# 切向畸变,如果需要精调可选
tangential_x = 2 * p1 * x_norm * y_norm + p2 * (r2 + 2 * x_norm ** 2)
tangential_y = p1 * (r2 + 2 * y_norm ** 2) + 2 * p2 * x_norm * y_norm

# 综合畸变坐标
x_distorted = x_norm * radial_distortion + tangential_x
y_distorted = y_norm * radial_distortion + tangential_y

""" 步骤3: 将畸变后的归一化坐标映射回原始图像的像素坐标 """
u_dist = x_distorted * fx + cx
v_dist = y_distorted * fy + cy
# 此时u_dist,v_dist为畸变后的像素坐标,可用于从原始图像提取像素值。eg:
# 假设u_dist[0,0] = 100, v_dist[0,0] = 200
# 则表示校正后图像[0,0]位置的像素值得从畸变图的[200,100]位置获取

""" 步骤4: 从原始图像获取像素值,提供了最邻近插值方法 """
x_nearest,y_nearest = np.round(x).astype(int), np.round(y).astype(int)
# 对x_nearest,y_nearest进行越界检测,确保不超出原始图像范围
# x = np.clip(x_nearest, 0, width - 1)
# y = np.clip(y_nearest, 0, height - 1)
array = np.stack((x_nearest,y_nearest), axis=2)
# np.save(r'C:/Users/23506/Desktop/map.npy', array)

# 把最后一个维度拼成字符串 "y,x"
str_xy = array[..., 1].astype(str) + ',' + array[..., 0].astype(str)  # (480, 640)
np.savetxt(r'__Data__\\FPGA全景会议相机\\十进制可读映射表.txt', str_xy, fmt='%s')  # 每行 640 个 "x,y"
flat = (array.reshape(-1, 2))[:, ::-1]  # (行*列,2)
np.savetxt(r'__Data__\\FPGA全景会议相机\\bit_stream.txt', flat, fmt='%03x%03x')  # 两列,用空格分隔
'''

# =================================================================================================


""
# =======================================[计算左右相机到中间相机的旋转矩阵]==============================

'''
# 能正常显示时,固定机位,分别将三个摄像头在显示器上的成像拍摄下来。能极其精确的算出单应性矩阵和旋转矩阵(!!当然同样必须保证内参矩阵完全正确,并且拍照的图片质量要高)
def compute_homography_for_three_images(images):
    """
    计算三张图像的单应性矩阵，以中间图像为基准
    """
    if len(images) != 3:
        print("错误: 请提供3张图像")
        return None, None, None

    # 定义图像：左图、基准图、右图
    left_img = images[0]
    base_img = images[1]  # 中间图像作为基准
    right_img = images[2]

    print("图像尺寸:")
    print(f"左图: {left_img.shape}")
    print(f"基准图: {base_img.shape}")
    print(f"右图: {right_img.shape}")

    # 初始化SIFT特征检测器
    sift = cv2.SIFT_create()

    # 计算基准图的特征点和描述符
    print("\n步骤1: 计算基准图特征点...")
    kp_base, des_base = sift.detectAndCompute(base_img, None)
    print(f"基准图特征点数量: {len(kp_base)}")

    # 计算左图的特征点和描述符
    print("\n步骤2: 计算左图特征点...")
    kp_left, des_left = sift.detectAndCompute(left_img, None)
    print(f"左图特征点数量: {len(kp_left)}")

    # 计算右图的特征点和描述符
    print("\n步骤3: 计算右图特征点...")
    kp_right, des_right = sift.detectAndCompute(right_img, None)
    print(f"右图特征点数量: {len(kp_right)}")

    # 初始化FLANN匹配器
    FLANN_INDEX_KDTREE = 1
    index_params = dict(algorithm=FLANN_INDEX_KDTREE, trees=5)
    search_params = dict(checks=50)
    flann = cv2.FlannBasedMatcher(index_params, search_params)

    # 计算左图到基准图的单应性矩阵
    print("\n步骤4: 计算左图到基准图的单应性矩阵...")
    H_left_to_base = compute_single_homography(des_left, des_base, kp_left, kp_base, flann, "左图到基准图")

    # 计算右图到基准图的单应性矩阵
    print("\n步骤5: 计算右图到基准图的单应性矩阵...")
    H_right_to_base = compute_single_homography(des_right, des_base, kp_right, kp_base, flann, "右图到基准图")

    return H_left_to_base, H_right_to_base, (kp_base, kp_left, kp_right)

def compute_single_homography(des1, des2, kp1, kp2, flann, match_name):
    """
    计算单应性矩阵的辅助函数
    """
    # 特征匹配
    matches = flann.knnMatch(des1, des2, k=2)

    # 应用Lowe's ratio test筛选优质匹配
    good_matches = []
    for m, n in matches:
        if m.distance < 0.7 * n.distance:
            good_matches.append(m)

    print(f"{match_name} - 原始匹配数: {len(matches)}, 优质匹配数: {len(good_matches)}")

    if len(good_matches) >= 4:
        # 建立点对应关系：将图像1的点映射到图像2
        src_pts = np.float32([kp1[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
        dst_pts = np.float32([kp2[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)

        # 使用RANSAC计算单应性矩阵
        H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)

        if H is not None:
            inlier_count = np.sum(mask)
            inlier_ratio = inlier_count / len(good_matches)
            print(f"{match_name} - 内点数量: {inlier_count}, 内点比例: {inlier_ratio:.3f}")
            print(f"{match_name} - 单应性矩阵:\n{H}")
            return H
        else:
            print(f"{match_name} - 单应性矩阵计算失败")
            return None
    else:
        print(f"{match_name} - 优质匹配点不足，无法计算单应性矩阵")
        return None

def draw_matches(img1, kp1, img2, kp2, good_matches, title):
    """绘制特征点匹配结果"""
    match_img = cv2.drawMatches(img1, kp1, img2, kp2, good_matches, None,
                                flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
    return cv2.cvtColor(match_img, cv2.COLOR_BGR2RGB)

def get_feature_matches(des1, des2, kp1, kp2, flann):
    """获取特征点匹配结果"""
    matches = flann.knnMatch(des1, des2, k=2)
    good_matches = []
    for m, n in matches:
        if m.distance < 0.7 * n.distance:
            good_matches.append(m)
    return good_matches

def visualize_results(images, keypoints, H_left, H_right):
    """
    使用matplotlib可视化所有结果
    """
    left_img, base_img, right_img = images
    kp_base, kp_left, kp_right = keypoints

    # 初始化FLANN匹配器用于获取匹配结果
    FLANN_INDEX_KDTREE = 1
    index_params = dict(algorithm=FLANN_INDEX_KDTREE, trees=5)
    search_params = dict(checks=50)
    flann = cv2.FlannBasedMatcher(index_params, search_params)

    # 获取匹配结果
    sift = cv2.SIFT_create()
    _, des_base = sift.detectAndCompute(base_img, None)
    _, des_left = sift.detectAndCompute(left_img, None)
    _, des_right = sift.detectAndCompute(right_img, None)

    left_base_matches = get_feature_matches(des_left, des_base, kp_left, kp_base, flann)
    right_base_matches = get_feature_matches(des_right, des_base, kp_right, kp_base, flann)

    # 创建4x3的子图布局
    fig, axes = plt.subplots(4, 3, figsize=(15, 20))
    fig.suptitle('Three-Image Homography Analysis', fontsize=16, fontweight='bold')

    # 第一行：左中右的原图
    axes[0, 0].imshow(cv2.cvtColor(left_img, cv2.COLOR_BGR2RGB))
    axes[0, 0].set_title('Left Image (Original)')
    axes[0, 0].axis('off')

    axes[0, 1].imshow(cv2.cvtColor(base_img, cv2.COLOR_BGR2RGB))
    axes[0, 1].set_title('Base Image (Original)')
    axes[0, 1].axis('off')

    axes[0, 2].imshow(cv2.cvtColor(right_img, cv2.COLOR_BGR2RGB))
    axes[0, 2].set_title('Right Image (Original)')
    axes[0, 2].axis('off')

    # 第二行：左中右图的SIFT特征点
    left_with_kp = cv2.drawKeypoints(left_img, kp_left, None,
                                     flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
    axes[1, 0].imshow(cv2.cvtColor(left_with_kp, cv2.COLOR_BGR2RGB))
    axes[1, 0].set_title(f'Left Image Features\n({len(kp_left)} keypoints)')
    axes[1, 0].axis('off')

    base_with_kp = cv2.drawKeypoints(base_img, kp_base, None,
                                     flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
    axes[1, 1].imshow(cv2.cvtColor(base_with_kp, cv2.COLOR_BGR2RGB))
    axes[1, 1].set_title(f'Base Image Features\n({len(kp_base)} keypoints)')
    axes[1, 1].axis('off')

    right_with_kp = cv2.drawKeypoints(right_img, kp_right, None,
                                      flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
    axes[1, 2].imshow(cv2.cvtColor(right_with_kp, cv2.COLOR_BGR2RGB))
    axes[1, 2].set_title(f'Right Image Features\n({len(kp_right)} keypoints)')
    axes[1, 2].axis('off')

    # 第三行：左图和中图特征点匹配结果、右图和中图特征匹配结果
    if len(left_base_matches) > 0:
        left_base_match_img = draw_matches(left_img, kp_left, base_img, kp_base,
                                           left_base_matches[:50], "Left-Base Matches")
        axes[2, 0].imshow(left_base_match_img)
        axes[2, 0].set_title(f'Left-Base Matches\n({len(left_base_matches)} matches)')
        axes[2, 0].axis('off')
    else:
        axes[2, 0].axis('off')
        axes[2, 0].text(0.5, 0.5, 'No matches found', ha='center', va='center',
                        transform=axes[2, 0].transAxes, fontsize=12)

    # 中间子图显示单应性矩阵信息
    info_text = "Homography Matrices:\n\n"
    if H_left is not None:
        info_text += "Left → Base:\n"
        for i in range(3):
            info_text += f"[{H_left[i, 0]:.3f}, {H_left[i, 1]:.3f}, {H_left[i, 2]:.3f}]\n"
    else:
        info_text += "Left → Base: Failed\n"

    info_text += "\n"

    if H_right is not None:
        info_text += "Right → Base:\n"
        for i in range(3):
            info_text += f"[{H_right[i, 0]:.3f}, {H_right[i, 1]:.3f}, {H_right[i, 2]:.3f}]\n"
    else:
        info_text += "Right → Base: Failed"

    axes[2, 1].text(0.1, 0.5, info_text, fontfamily='monospace', fontsize=9,
                    verticalalignment='center', transform=axes[2, 1].transAxes)
    axes[2, 1].set_title('Homography Matrices', fontweight='bold')
    axes[2, 1].axis('off')

    if len(right_base_matches) > 0:
        right_base_match_img = draw_matches(right_img, kp_right, base_img, kp_base,
                                            right_base_matches[:50], "Right-Base Matches")
        axes[2, 2].imshow(right_base_match_img)
        axes[2, 2].set_title(f'Right-Base Matches\n({len(right_base_matches)} matches)')
        axes[2, 2].axis('off')
    else:
        axes[2, 2].axis('off')
        axes[2, 2].text(0.5, 0.5, 'No matches found', ha='center', va='center',
                        transform=axes[2, 2].transAxes, fontsize=12)

    # 第四行：左图单应性变换后的图像、右图单应性变换后的图像
    if H_left is not None:
        h, w = base_img.shape[:2]
        left_transformed = cv2.warpPerspective(left_img, H_left, (w, h))
        axes[3, 0].imshow(cv2.cvtColor(left_transformed, cv2.COLOR_BGR2RGB))
        axes[3, 0].set_title('Left Image Transformed\n(to Base Coordinates)')
        axes[3, 0].axis('off')
    else:
        axes[3, 0].axis('off')
        axes[3, 0].text(0.5, 0.5, 'Transformation failed', ha='center', va='center',
                        transform=axes[3, 0].transAxes, fontsize=12)

    # 中间显示基准图作为参考
    axes[3, 1].imshow(cv2.cvtColor(base_img, cv2.COLOR_BGR2RGB))
    axes[3, 1].set_title('Base Image (Reference)')
    axes[3, 1].axis('off')

    if H_right is not None:
        h, w = base_img.shape[:2]
        right_transformed = cv2.warpPerspective(right_img, H_right, (w, h))
        axes[3, 2].imshow(cv2.cvtColor(right_transformed, cv2.COLOR_BGR2RGB))
        axes[3, 2].set_title('Right Image Transformed\n(to Base Coordinates)')
        axes[3, 2].axis('off')
    else:
        axes[3, 2].axis('off')
        axes[3, 2].text(0.5, 0.5, 'Transformation failed', ha='center', va='center',
                        transform=axes[3, 2].transAxes, fontsize=12)

    plt.tight_layout()
    plt.show()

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
    print(f"行列式: {np.linalg.det(R):.6f}. 应该近似等于1")
    print(f"是否正交: {np.allclose(R @ R.T, np.eye(3))}")
    print(f"[{R[0][0]} {R[0][1]} {R[0][2]}; {R[1][0]} {R[1][1]} {R[1][2]}; {R[2][0]} {R[2][1]} {R[2][2]}]")
    return R

# 主程序
if __name__ == "__main__":

    image_paths = [
        r"C:\Users\23506\Desktop\t_0.jpg",  # 左图
        r"C:\Users\23506\Desktop\t_1.jpg",  # 中间基准图
        r"C:\Users\23506\Desktop\t_2.jpg"  # 右图
    ]
    # 测试用
    images = [cv2.imread(path) for path in image_paths]
    # 实际使用
    # images = [cv2.resize(cv2.imread(path), (1280, 720)) for path in image_paths]

    # 内参矩阵
    width, height = images[0].shape[1], images[0].shape[0]
    K = np.array([[width, 0, width / 2],
                  [0, height, height / 2],
                  [0, 0, 1]])

    # 计算单应性矩阵
    H_left_to_base, H_right_to_base, keypoints = compute_homography_for_three_images(images)
    # 可视化结果
    visualize_results(images, keypoints, H_left_to_base, H_right_to_base)

    # 根据内参矩阵和相机内参计算旋转矩阵
    R_left = opencv_style_homography_decomposition(H_left_to_base, K, K, keypoints[0], keypoints[1])
    R_right = opencv_style_homography_decomposition(H_right_to_base, K, K, keypoints[0], keypoints[2])
    # 上面旋转矩阵求解方法如果计算失败,改用下面的简化版
    # R_left = homography_to_rotation(H_left_to_base, K, K)
    # R_right = homography_to_rotation(H_right_to_base, K, K)
    print(" "+"="*50)
    print(" "+"相机相对旋转矩阵计算结果>:")
    print(" "+"="*50)
    print("左相机到基准相机的旋转矩阵 R_left:\n", R_left)
    print(f"行列式: {np.linalg.det(R_left):.6f}。 -- 应该近似等于1")
    print(f"是否正交: {np.allclose(R_left @ R_left.T, np.eye(3))}")
    print("右相机到基准相机的旋转矩阵 R_right:\n", R_right)
    print(f"行列式: {np.linalg.det(R_right):.6f}。 -- 应该近似等于1")
    print(f"是否正交: {np.allclose(R_right @ R_right.T, np.eye(3))}")
    print("\n\n "+"="*50)
    print("matlab输入>: ")
    print(f"R = [{R_left[0][0]} {R_left[0][1]} {R_left[0][2]}; {R_left[1][0]} {R_left[1][1]} {R_left[1][2]}; {R_left[2][0]} {R_left[2][1]} {R_left[2][2]}];")
    print(f"R = [{R_right[0][0]} {R_right[0][1]} {R_right[0][2]}; {R_right[1][0]} {R_right[1][1]} {R_right[1][2]}; {R_right[2][0]} {R_right[2][1]} {R_right[2][2]}];")
'''

# =================================================================================================























"""
def my_pyrDown(image):
    # 1. 高斯模糊
    kernel = np.array([
        [1, 4, 6, 4, 1],
        [4, 16, 24, 16, 4],
        [6, 24, 36, 24, 6],
        [4, 16, 24, 16, 4],
        [1, 4, 6, 4, 1]
    ]) / 256.0
    blurred = cv2.filter2D(image, -1, kernel, borderType=cv2.BORDER_REFLECT_101)

    # 2. 降采样（保留奇数行和奇数列）
    downsampled = blurred[::2, ::2]
    return downsampled

def build_gaussian_pyramid(image, levels=4):
    pyramid = [image]
    for _ in range(levels-1):
        # 1. 高斯模糊（OpenCV的pyrDown已内置模糊,一般是5*5的服从高斯分布的卷积kernel）
        # 2. 降采样（对第一步得到的图像去除偶数行列,使其像素变为原图的1/4）
        # 3. 将得到的图像返回为image,并添加到pyramid列表中
        # 具体实现如上my_pyrDown函数：

        image = cv2.pyrDown(image)
        pyramid.append(image)
    return pyramid
    from main import get_photo
def sift_match_and_stitch(img1, img2, blend=True):
    # 1. SIFT特征点提取
    sift = cv2.SIFT_create()
    kps1, descs1 = sift.detectAndCompute(img1, None)
    kps2, descs2 = sift.detectAndCompute(img2, None)

    # 2. KNN匹配
    bf = cv2.BFMatcher()
    matches = bf.knnMatch(descs1, descs2, k=2)
    good = []
    for m, n in matches:
        if m.distance < 0.75 * n.distance:  # Lowe's ratio test
            good.append(m)

    if len(good) < 4:
        raise Exception("Not enough good matches found")

    # 3. 单应性矩阵估算
    src_pts = np.float32([kps1[m.queryIdx].pt for m in good]).reshape(-1, 1, 2)
    dst_pts = np.float32([kps2[m.trainIdx].pt for m in good]).reshape(-1, 1, 2)
    H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)

    # 4. 图像变换与融合
    h1, w1 = img1.shape[:2]
    h2, w2 = img2.shape[:2]
    pts = np.float32([[0, 0], [0, h1], [w1, h1], [w1, 0]]).reshape(-1, 1, 2)
    dst = cv2.perspectiveTransform(pts, H)
    [xmin, ymin] = np.int32(dst.min(axis=0).ravel())
    [xmax, ymax] = np.int32(dst.max(axis=0).ravel())
    trans = [-xmin, -ymin]
    # 计算出单应性矩阵H_trans,将img1变换到img2的坐标系
    H_trans = np.array([[1, 0, trans[0]], [0, 1, trans[1]], [0, 0, 1]]) @ H

    # 合成输出图像
    result = cv2.warpPerspective(img1, H_trans, (w2 + trans[0], h2 + trans[1]))

    # 创建img2在结果图像中的正确位置
    img2_warped = np.zeros_like(result)
    img2_warped[trans[1]:h2 + trans[1], trans[0]:w2 + trans[0]] = img2

    # 可选：对重叠区域加权融合
    if blend:
        # 创建掩码
        mask1 = (result > 0).astype(np.uint8)
        mask2 = (img2_warped > 0).astype(np.uint8)
        overlap = mask1 & mask2

        # 只对重叠区域进行融合
        result[overlap == 1] = (result[overlap == 1] * 0.5 + img2_warped[overlap == 1] * 0.5).astype(np.uint8)

        # 将非重叠部分从img2复制到结果中
        result[mask2 == 1] = img2_warped[mask2 == 1]
    else:
        result[trans[1]:h2 + trans[1], trans[0]:w2 + trans[0]] = img2

    return result
cap = cv2.VideoCapture(0,cv2.CAP_DSHOW)  # 打开默认摄像头
images = get_photo(cap,Distortion_correction=True)
stitched = sift_match_and_stitch(images[0], images[1], blend=True)
"""