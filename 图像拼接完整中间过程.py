import cv2
import numpy as np


def improved_blending_method(warped_img, base_img, overlap_region_mask=None):
    """
    改进的融合方法：尝试最佳缝合线搜索，若效果不佳则使用多频段融合。
    """
    # 方案一：尝试使用最佳缝合线（GraphCut Seam）
    try:
        # 创建一个简单的掩码，标识warped_img和base_img的有效（非黑色）像素区域
        mask1 = cv2.cvtColor(base_img, cv2.COLOR_BGR2GRAY)
        mask1 = (mask1 > 0).astype(np.uint8) * 255
        mask2 = cv2.cvtColor(warped_img, cv2.COLOR_BGR2GRAY)
        mask2 = (mask2 > 0).astype(np.uint8) * 255

        # 计算重叠区域，如果未提供则通过逻辑与得到
        if overlap_region_mask is None:
            overlap_region = cv2.bitwise_and(mask1, mask2)
        else:
            overlap_region = overlap_region_mask

        # 寻找重叠区域的边界框，以缩小GraphCut的计算范围
        points = cv2.findNonZero(overlap_region)
        if points is not None:
            x, y, w, h = cv2.boundingRect(points)
            # 提取重叠区域的ROI
            roi1 = base_img[y:y+h, x:x+w]
            roi2 = warped_img[y:y+h, x:x+w]
            roi_mask1 = mask1[y:y+h, x:x+w]
            roi_mask2 = mask2[y:y+h, x:x+w]

            # 计算差异图，作为GraphCut的代价
            diff = cv2.absdiff(roi1, roi2)
            diff_gray = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255.0

            # 使用GrabCut算法（作为GraphCut的近似）来寻找最佳缝合线
            # 首先初始化一个矩形区域，这里我们使用整个重叠ROI
            rect = (0, 0, w-1, h-1)
            bgd_model = np.zeros((1, 65), np.float64)
            fgd_model = np.zeros((1, 65), np.float64)
            # 初始化掩码，这里假设所有像素都是可能的背景（GC_PR_FGD）
            mask_gc = np.zeros(roi1.shape[:2], dtype=np.uint8)
            mask_gc[:, :] = cv2.GC_PR_FGD
            # 将非重叠区域标记为确定背景（GC_BGD）或确定前景（GC_FGD）
            mask_gc[roi_mask1 == 0] = cv2.GC_BGD   # 图1无效区域为背景
            mask_gc[roi_mask2 == 0] = cv2.GC_FGD   # 图2无效区域为前景

            # 运行GrabCut
            cv2.grabCut(roi1, mask_gc, rect, bgd_model, fgd_model, 5, cv2.GC_INIT_WITH_MASK)
            # 提取结果掩码：GC_FGD和GC_PR_FGD为前景（即使用图2的区域）
            seam_mask_roi = np.where((mask_gc == cv2.GC_FGD) | (mask_gc == cv2.GC_PR_FGD), 1, 0).astype(np.uint8)

            # 创建一个全图掩码，并将ROI区域的缝合线结果放进去
            full_seam_mask = np.zeros(base_img.shape[:2], dtype=np.uint8)
            full_seam_mask[y:y+h, x:x+w] = seam_mask_roi

            # 应用缝合线掩码：在缝合线一侧用图1，另一侧用图2
            result_seam = base_img.copy()
            # 在缝合线掩码为1（前景）的位置，用warped_img的像素替换
            result_seam[full_seam_mask == 1] = warped_img[full_seam_mask == 1]

            # 检查缝合线两侧的差异是否足够小，如果差异过大，说明缝合线可能不理想，转而使用多频段融合
            avg_diff_on_seam = np.mean(diff_gray[seam_mask_roi == 1])
            if avg_diff_on_seam < 0.3: # 设置一个差异阈值，可根据实际情况调整
                print(f"使用最佳缝合线融合，缝合线区域平均差异: {avg_diff_on_seam:.3f}")
                return result_seam
            else:
                print(f"最佳缝合线区域差异过大({avg_diff_on_seam:.3f})，转而使用多频段融合")
    except Exception as e:
        print(f"最佳缝合线搜索失败 ({e})，将使用多频段融合")

    # 方案二：使用OpenCV的多频段融合器 (cv2.detail_MultiBandBlender)
    try:
        # 注意：detail模块通常在opencv-contrib-python中
        blender = cv2.detail_MultiBandBlender(try_gpu=False, num_bands=5) # num_bands通常设置为5左右

        # 计算最终全景图的大小（包含base_img和warped_img的所有区域）
        h1, w1 = base_img.shape[:2]
        h2, w2 = warped_img.shape[:2]
        corners_base = np.array([[0,0], [0, h1], [w1, h1], [w1, 0]])
        corners_warped = np.array([[0,0], [0, h2], [w2, h2], [w2, 0]])
        all_corners = np.vstack((corners_base, corners_warped))
        [x_min, y_min] = np.int32(all_corners.min(axis=0))
        [x_max, y_max] = np.int32(all_corners.max(axis=0))
        panorama_size = (x_max - x_min, y_max - y_min)

        # 初始化融合器，设置目标区域
        blender.prepare(cv2.Rect(0, 0, panorama_size[0], panorama_size[1]))

        # 创建掩码（标识图像的有效区域）
        mask_base = (cv2.cvtColor(base_img, cv2.COLOR_BGR2GRAY) > 0).astype(np.uint8) * 255
        mask_warped = (cv2.cvtColor(warped_img, cv2.COLOR_BGR2GRAY) > 0).astype(np.uint8) * 255

        # 将图像和掩码送入融合器（需要确定它们在最终画布上的位置）
        # 假设base_img位于画布的原点 (0,0)
        blender.feed(base_img.astype(np.float32), mask_base, (0, 0))
        # warped_img可能经过变换，其左上角坐标需要计算，这里假设它已经和base_img在同一坐标系对齐
        # 简单起见，这里假设warped_img已经与base_img对齐，其左上角也在(0,0)，实际应用中需要根据单应性变换计算偏移量(tl)
        tl_x = 0 # 实际应为warped_img在最终画布上的x偏移
        tl_y = 0 # 实际应为warped_img在最终画布上的y偏移
        blender.feed(warped_img.astype(np.float32), mask_warped, (tl_x, tl_y))

        # 执行融合
        result_panorama = np.zeros((panorama_size[1], panorama_size[0], 3), dtype=np.float32)
        result_mask = np.zeros((panorama_size[1], panorama_size[0]), dtype=np.uint8)
        blender.blend(result_panorama, result_mask)

        # 转换回8位图像
        result_panorama = (result_panorama * 255).clip(0, 255).astype(np.uint8)
        print("使用多频段融合完成")
        return result_panorama

    except Exception as e:
        print(f"多频段融合也失败 ({e})，回退到线性融合")
        # 回退方案：简单的线性融合
        # 创建权重图（根据有效像素区域的距离）
        dist1 = cv2.distanceTransform(mask_base, cv2.DIST_L2, 5)
        dist2 = cv2.distanceTransform(mask_warped, cv2.DIST_L2, 5)
        total_dist = dist1 + dist2
        total_dist[total_dist == 0] = 1 # 避免除零
        weight1 = dist1 / total_dist
        weight2 = dist2 / total_dist
        # 应用加权
        result_linear = np.zeros_like(base_img, dtype=np.float32)
        for c in range(3):
            result_linear[:, :, c] = base_img[:, :, c].astype(np.float32) * weight1 + warped_img[:, :, c].astype(np.float32) * weight2
        return result_linear.clip(0, 255).astype(np.uint8)


def detailed_stitch(img1, img2):
    """
    分步实现图像拼接，修正了单应性矩阵方向和融合逻辑
    """
    # Step 1: 特征检测与描述符提取
    print("Step 1: 检测特征点并计算描述符...")
    sift = cv2.SIFT_create()
    kp1, des1 = sift.detectAndCompute(img1, None)
    kp2, des2 = sift.detectAndCompute(img2, None)

    # 可视化特征点
    img1_kp = cv2.drawKeypoints(img1, kp1, None, flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
    img2_kp = cv2.drawKeypoints(img2, kp2, None, flags=cv2.DRAW_MATCHES_FLAGS_DRAW_RICH_KEYPOINTS)
    print(f"图像1特征点数量: {len(kp1)}")
    print(f"图像2特征点数量: {len(kp2)}")

    # Step 2: 特征匹配
    print("Step 2: 进行特征点匹配...")
    FLANN_INDEX_KDTREE = 1
    index_params = dict(algorithm=FLANN_INDEX_KDTREE, trees=5)
    search_params = dict(checks=50)
    flann = cv2.FlannBasedMatcher(index_params, search_params)

    matches = flann.knnMatch(des1, des2, k=2)

    # 应用Lowe's ratio test筛选优质匹配
    good_matches = []
    for m, n in matches:
        if m.distance < 0.7 * n.distance:
            good_matches.append(m)

    print(f"原始匹配数: {len(matches)}")
    print(f"经Lowe's ratio test筛选后匹配数: {len(good_matches)}")

    # 可视化匹配结果
    match_img = cv2.drawMatches(img1, kp1, img2, kp2, good_matches, None,
                                flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)

    # Step 3: 计算单应性矩阵 (关键修正点)
    print("Step 3: 计算单应性矩阵...")
    if len(good_matches) >= 4:
        # ！！！核心修正：正确建立点对应关系 ！！！
        # 目标：将img2（右图）变换到img1（左图）的坐标系
        # src_pts应该是img2中的点（要变换的图像），dst_pts应该是img1中的点（目标坐标系）
        src_pts = np.float32([kp2[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)  # img2的点
        dst_pts = np.float32([kp1[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)  # img1的点

        # 使用RANSAC算法计算单应性矩阵
        # H是将img2的点映射到img1坐标系的变换矩阵[6,8](@ref)
        H, mask = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
        print(f"单应性矩阵H (从img2到img1):\n{H}")

        # 可视化RANSAC内点
        inlier_mask = mask.ravel().tolist()
        inlier_matches = [good_matches[i] for i in range(len(good_matches)) if inlier_mask[i]]
        inlier_match_img = cv2.drawMatches(img1, kp1, img2, kp2, inlier_matches, None,
                                           flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
        print(f"RANSAC内点数量: {np.sum(mask)}")
    else:
        print("错误: 匹配点不足，无法计算单应性矩阵")
        return None, None

    # Step 4: 图像变换与画布计算
    print("Step 4: 进行图像变换与画布计算...")

    # 计算图像尺寸
    h1, w1 = img1.shape[:2]
    h2, w2 = img2.shape[:2]

    # 获取图像2的四个角点并应用单应性矩阵变换[6](@ref)
    corners2 = np.float32([[0, 0], [0, h2], [w2, h2], [w2, 0]]).reshape(-1, 1, 2)
    warped_corners2 = cv2.perspectiveTransform(corners2, H)

    # 获取图像1的四个角点
    corners1 = np.float32([[0, 0], [0, h1], [w1, h1], [w1, 0]]).reshape(-1, 1, 2)

    # 合并所有角点，计算全景图尺寸
    all_corners = np.concatenate((corners1, warped_corners2), axis=0)
    [x_min, y_min] = np.int32(all_corners.min(axis=0).ravel() - 0.5)
    [x_max, y_max] = np.int32(all_corners.max(axis=0).ravel() + 0.5)

    # 计算平移变换，确保所有点坐标为正
    translation_dist = [-x_min, -y_min]
    translation_mat = np.array([[1, 0, translation_dist[0]],
                                [0, 1, translation_dist[1]],
                                [0, 0, 1]])

    # 应用变换：将单应性矩阵与平移矩阵结合[6](@ref)
    H_translated = translation_mat.dot(H)

    # 对img2进行透视变换（将右图变换到左图坐标系）
    panorama_width = x_max - x_min
    panorama_height = y_max - y_min
    warped_img2 = cv2.warpPerspective(img2, H_translated, (panorama_width, panorama_height))

    # Step 5: 改进的图像融合
    print("Step 5: 执行图像融合...")

    # 创建全景图画布，将img1放置到正确位置
    panorama = np.zeros((panorama_height, panorama_width, 3), dtype=np.uint8)
    panorama[translation_dist[1]:translation_dist[1] + h1,
    translation_dist[0]:translation_dist[0] + w1] = img1

    # 应用改进的融合算法
    #result_blended = improved_blending_method(panorama, warped_img2)  # 注意参数顺序：变换后的图像，基础图像
    result_blended = advanced_blending(panorama, warped_img2, translation_dist[0], translation_dist[1], w1, h1)

    # 裁剪黑色边框
    result_cropped = auto_crop(result_blended)

    # 收集各步骤可视化结果
    step_results = {
        'feature_img1': img1_kp,
        'feature_img2': img2_kp,
        'matches': match_img,
        'inlier_matches': inlier_match_img,
        'warped': warped_img2,
        'blended': result_blended,
        'final': result_cropped
    }

    return result_cropped, step_results


def advanced_blending(panorama, warped_img, offset_x, offset_y, img1_width, img1_height):
    """
    改进的图像融合算法，实现平滑过渡[4,5](@ref)
    """
    # 创建掩码标识有效像素区域
    mask_pano = (cv2.cvtColor(panorama, cv2.COLOR_BGR2GRAY) > 0).astype(np.float32)
    mask_warped = (cv2.cvtColor(warped_img, cv2.COLOR_BGR2GRAY) > 0).astype(np.float32)

    # 找到重叠区域
    overlap = mask_pano * mask_warped

    # 初始化结果为变换后的图像
    result = warped_img.copy().astype(np.float32)
    panorama_float = panorama.astype(np.float32)

    # 找到重叠区域的左右边界
    rows, cols = np.where(overlap)
    if len(cols) == 0:
        # 没有重叠区域，直接组合
        result[mask_pano.astype(bool)] = panorama_float[mask_pano.astype(bool)]
        return np.clip(result, 0, 255).astype(np.uint8)


    col_min, col_max = cols.min(), cols.max()

    # 对重叠区域进行加权融合
    for row, col in zip(rows, cols):
        if overlap[row, col] > 0:
            # 计算基于水平位置的权重（在重叠区域内线性过渡）
            weight = (col - col_min) / (col_max - col_min) if col_max != col_min else 0.5
            weight = np.clip(weight, 0, 1)

            # 加权平均融合
            result[row, col] = (weight * warped_img[row, col].astype(np.float32) +
                                (1 - weight) * panorama[row, col].astype(np.float32))

    # 非重叠区域：全景图区域使用原图，变换图像区域使用变换后的图像
    result[(mask_pano > 0) & (overlap == 0)] = panorama_float[(mask_pano > 0) & (overlap == 0)]

    return np.clip(result, 0, 255).astype(np.uint8)


def auto_crop(image):
    """自动裁剪黑色边框[6](@ref)"""
    if image is None or image.size == 0:
        return image

    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    _, thresh = cv2.threshold(gray, 1, 255, cv2.THRESH_BINARY)

    contours, _ = cv2.findContours(thresh, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)

    if contours:
        cnt = max(contours, key=cv2.contourArea)
        x, y, w, h = cv2.boundingRect(cnt)
        cropped = image[y:y + h, x:x + w]
        return cropped
    else:
        return image


# 主程序：使用示例
if __name__ == "__main__":
    images = [cv2.imread(r"C:\Users\23506\Desktop\t_1.jpg"), cv2.imread(r"C:\Users\23506\Desktop\t_2.jpg")]
    # images = [cv2.imread(r"__Data__/Input/B1.jpg"), cv2.imread(r"__Data__\Input\B3.jpg")]

    # 执行分步拼接
    result, step_results = detailed_stitch(images[0], images[1])

    # 显示各步骤结果
    cv2.imshow('1. Image1 Features', step_results['feature_img1'])
    cv2.imshow('2. Image2 Features', step_results['feature_img2'])
    cv2.imshow('3. All Matches', step_results['matches'])
    cv2.imshow('4. RANSAC Inlier Matches', step_results['inlier_matches'])
    cv2.imshow('5. After Warping', step_results['warped'])
    cv2.imshow('6. After Blending', step_results['blended'])
    cv2.imshow('7. Final Cropped Result', result)


    # 保存结果
    cv2.imwrite(r"C:\Users\23506\Desktop\result2.png", result)
    print("拼接完成!")

    cv2.waitKey(0)
    cv2.destroyAllWindows()

