import cv2
import numpy as np
from typing import List, Tuple
import matplotlib.pyplot as plt


def find_minimal_seams(images: List[np.ndarray], overlap_ratios: List[float] = [0.3, 0.3]) -> Tuple[
    List[np.ndarray], List[np.ndarray]]:
    min_height = min(img.shape[0] for img in images)
    min_width = min(img.shape[1] for img in images)

    cropped_images = []
    for img in images:
        h, w = img.shape[:2]
        start_h = (h - min_height) // 2
        start_w = (w - min_width) // 2
        cropped = img[start_h:start_h + min_height, start_w:start_w + min_width]
        cropped_images.append(cropped)

    print(f"Cropped size: {min_height}x{min_width}")

    overlap_width12 = int(min_width * overlap_ratios[0])
    overlap_width23 = int(min_width * overlap_ratios[1])

    seam_mask12 = find_single_seam(cropped_images[0], cropped_images[1],
                                   overlap_width12, 'left')
    seam_mask23 = find_single_seam(cropped_images[1], cropped_images[2],
                                   overlap_width23, 'right')

    return [seam_mask12, seam_mask23], cropped_images


def find_single_seam(img1: np.ndarray, img2: np.ndarray,
                     overlap_width: int, side: str) -> np.ndarray:
    h, w = img1.shape[:2]

    if side == 'left':
        overlap1 = img1[:, -overlap_width:]
        overlap2 = img2[:, :overlap_width]
        seam_start_x = w - overlap_width
    else:
        overlap1 = img1[:, :overlap_width]
        overlap2 = img2[:, -overlap_width:]
        seam_start_x = 0

    if len(overlap1.shape) == 3:
        gray1 = cv2.cvtColor(overlap1, cv2.COLOR_BGR2GRAY)
        gray2 = cv2.cvtColor(overlap2, cv2.COLOR_BGR2GRAY)
    else:
        gray1 = overlap1
        gray2 = overlap2

    diff_map = cv2.absdiff(gray1, gray2).astype(np.float32)
    seam_path = find_minimal_seam_path(diff_map)
    seam_mask = create_seam_mask(seam_path, h, w, overlap_width, side, seam_start_x)

    return seam_mask


def find_minimal_seam_path(diff_map: np.ndarray) -> List[int]:
    h, w = diff_map.shape
    cost_map = np.zeros_like(diff_map)
    path_map = np.zeros_like(diff_map, dtype=int)

    cost_map[0, :] = diff_map[0, :]
    path_map[0, :] = -1

    for y in range(1, h):
        for x in range(w):
            prev_x_options = [x - 1, x, x + 1]
            prev_x_options = [px for px in prev_x_options if 0 <= px < w]

            min_cost = float('inf')
            best_prev_x = -1
            for px in prev_x_options:
                if cost_map[y - 1, px] < min_cost:
                    min_cost = cost_map[y - 1, px]
                    best_prev_x = px

            cost_map[y, x] = diff_map[y, x] + min_cost
            path_map[y, x] = best_prev_x

    min_x = np.argmin(cost_map[-1, :])
    path = [min_x]

    for y in range(h - 1, 0, -1):
        min_x = path_map[y, min_x]
        path.append(min_x)

    return path[::-1]


def create_seam_mask(seam_path: List[int], height: int, width: int,
                     overlap_width: int, side: str, seam_start_x: int) -> np.ndarray:
    seam_mask = np.zeros((height, width), dtype=np.uint8)

    for y, x_in_overlap in enumerate(seam_path):
        if side == 'left':
            seam_x = seam_start_x + x_in_overlap
            seam_mask[y, :seam_x] = 255
        else:
            seam_x = seam_start_x + x_in_overlap
            seam_mask[y, seam_x:] = 255

    return seam_mask


def apply_seam_mask_corrected(images: List[np.ndarray], seam_masks: List[np.ndarray]) -> List[np.ndarray]:
    """正确应用拼缝掩码：图1左侧不掩盖，图3右侧不掩盖"""
    masked_images = []
    min_height, min_width = images[0].shape[:2]

    # 图像1（左图）：保留整个左侧 + 拼缝1左侧部分
    mask1 = np.ones((min_height, min_width), dtype=np.uint8) * 255
    # 右侧重叠区域根据拼缝决定
    for y in range(min_height):
        seam_pos = np.where(seam_masks[0][y] == 255)[0]
        if len(seam_pos) > 0:
            cut_x = seam_pos[-1]
            mask1[y, cut_x:] = 0  # 拼缝右侧部分掩盖

    masked1 = cv2.bitwise_and(images[0], images[0], mask=mask1)
    masked_images.append(masked1)

    # 图像2（中间图）：保留拼缝1右侧和拼缝2左侧部分
    mask2 = np.zeros((min_height, min_width), dtype=np.uint8)
    for y in range(min_height):
        # 拼缝1的右侧部分
        seam_pos1 = np.where(seam_masks[0][y] == 255)[0]
        if len(seam_pos1) > 0:
            cut_x1 = seam_pos1[-1]
            # 拼缝2的左侧部分
            seam_pos2 = np.where(seam_masks[1][y] == 255)[0]
            if len(seam_pos2) > 0:
                cut_x2 = seam_pos2[-1]
                mask2[y, cut_x1:cut_x2] = 255

    masked2 = cv2.bitwise_and(images[1], images[1], mask=mask2)
    masked_images.append(masked2)

    # 图像3（右图）：保留拼缝2右侧 + 整个右侧
    mask3 = np.ones((min_height, min_width), dtype=np.uint8) * 255
    # 左侧重叠区域根据拼缝决定
    for y in range(min_height):
        seam_pos = np.where(seam_masks[1][y] == 255)[0]
        if len(seam_pos) > 0:
            cut_x = seam_pos[-1]
            mask3[y, :cut_x] = 0  # 拼缝左侧部分掩盖

    masked3 = cv2.bitwise_and(images[2], images[2], mask=mask3)
    masked_images.append(masked3)

    return masked_images


def create_simple_stitch(images: List[np.ndarray]) -> np.ndarray:
    """简单拼接：直接水平拼接三张图"""
    min_height = min(img.shape[0] for img in images)
    min_width = min(img.shape[1] for img in images)

    # 统一尺寸
    cropped_images = []
    for img in images:
        h, w = img.shape[:2]
        start_h = (h - min_height) // 2
        start_w = (w - min_width) // 2
        cropped = img[start_h:start_h + min_height, start_w:start_w + min_width]
        cropped_images.append(cropped)

    # 水平拼接
    panorama = np.hstack(cropped_images)
    return panorama


def blend_with_seams_final(images: List[np.ndarray], seam_masks: List[np.ndarray]) -> np.ndarray:
    """最终融合：正确应用拼缝逻辑"""
    min_height, min_width = images[0].shape[:2]

    # 创建全景图画布
    panorama = np.zeros((min_height, min_width * 3, 3), dtype=np.uint8)

    # 应用正确的掩码
    masked_images = apply_seam_mask_corrected(images, seam_masks)

    # 放置图像到全景图中
    panorama[:, :min_width] = masked_images[0]  # 左图
    panorama[:, min_width:min_width * 2] = masked_images[1]  # 中间图
    panorama[:, min_width * 2:min_width * 3] = masked_images[2]  # 右图

    return panorama, masked_images


def visualize_results(images: List[np.ndarray], seam_masks: List[np.ndarray],
                      masked_images: List[np.ndarray], final_panorama: np.ndarray,
                      simple_stitch: np.ndarray):
    """3行2列可视化"""
    fig, axes = plt.subplots(3, 2, figsize=(12, 15))

    # 第一行：原始图像
    axes[0, 0].imshow(cv2.cvtColor(images[0], cv2.COLOR_BGR2RGB))
    axes[0, 0].set_title('Left Image (Original)')
    axes[0, 0].axis('off')

    axes[0, 1].imshow(cv2.cvtColor(images[1], cv2.COLOR_BGR2RGB))
    axes[0, 1].set_title('Middle Image (Original)')
    axes[0, 1].axis('off')

    # 第二行：掩码处理后的图像
    axes[1, 0].imshow(cv2.cvtColor(masked_images[0], cv2.COLOR_BGR2RGB))
    axes[1, 0].set_title('Left Image (After Masking)')
    axes[1, 0].axis('off')

    axes[1, 1].imshow(cv2.cvtColor(masked_images[1], cv2.COLOR_BGR2RGB))
    axes[1, 1].set_title('Middle Image (After Masking)')
    axes[1, 1].axis('off')

    # 第三行：最终结果对比
    axes[2, 0].imshow(cv2.cvtColor(final_panorama, cv2.COLOR_BGR2RGB))
    axes[2, 0].set_title('Seam-Based Stitching')
    axes[2, 0].axis('off')

    axes[2, 1].imshow(cv2.cvtColor(simple_stitch, cv2.COLOR_BGR2RGB))
    axes[2, 1].set_title('Simple Stitching (No Seam)')
    axes[2, 1].axis('off')

    plt.tight_layout()
    plt.show()


# 测试代码
if __name__ == "__main__":
    # 加载图像
    img1 = cv2.imread(r'C:/Users/23506/left.png')
    img2 = cv2.imread(r'C:/Users/23506/Deiddle.png')
    img3 = cv2.imread(r'C:/Users/23506/Deight.png')

    # 如果图像加载失败，使用测试图像
    if img1 is None or img2 is None or img3 is None:
        print("Using test images")
        img1 = np.random.randint(0, 255, (607, 603, 3), dtype=np.uint8)
        img2 = np.random.randint(0, 255, (607, 579, 3), dtype=np.uint8)
        img3 = np.random.randint(0, 255, (607, 587, 3), dtype=np.uint8)

        # 添加颜色特征便于区分
        img1[:, :, 0] = 100  # 左图偏蓝
        img2[:, :, 1] = 100  # 中图偏绿
        img3[:, :, 2] = 100  # 右图偏红
    else:
        print("Images loaded successfully")

    images = [img1, img2, img3]

    print("Input image sizes:")
    for i, img in enumerate(images):
        print(f"Image {i + 1}: {img.shape}")

    # 查找拼缝
    seam_masks, cropped_images = find_minimal_seams(images, overlap_ratios=[0.3, 0.3])
    print(f"Seam mask sizes: {seam_masks[0].shape}, {seam_masks[1].shape}")

    # 创建简单拼接（直接拼接）
    simple_stitch = create_simple_stitch(images)

    # 创建基于拼缝的拼接
    final_panorama, masked_images = blend_with_seams_final(cropped_images, seam_masks)

    # 显示结果
    visualize_results(cropped_images, seam_masks, masked_images, final_panorama, simple_stitch)

    print("Processing completed!")