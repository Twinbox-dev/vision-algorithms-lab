import numpy as np
import matplotlib.pyplot as plt
import cv2


def plane_to_sphere_optimized(image_path, sphere_radius=1.0, output_size=800, crop_ratio=(1, 2)):
    """
    将平面图像映射到球面的优化版本

    参数:
    image_path: 输入图像路径
    sphere_radius: 球面半径
    output_size: 输出图像尺寸
    crop_ratio: 裁剪比例 (高度:宽度)
    """
    # 读取图像
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"无法加载图像: {image_path}")

    # 转换为RGB格式（Matplotlib使用）
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    height, width = img_rgb.shape[:2]

    # 按1:2比例裁剪图像（高度:宽度）[2,5](@ref)
    target_ratio = crop_ratio[1] / crop_ratio[0]  # 宽高比
    current_ratio = width / height

    if current_ratio > target_ratio:
        # 图像过宽，裁剪宽度
        new_width = int(height * target_ratio)
        start_x = (width - new_width) // 2
        cropped_img = img_rgb[:, start_x:start_x + new_width]
    else:
        # 图像过高，裁剪高度
        new_height = int(width / target_ratio)
        start_y = (height - new_height) // 2
        cropped_img = img_rgb[start_y:start_y + new_height, :]

    cropped_height, cropped_width = cropped_img.shape[:2]

    # 创建输出图像（白色背景）
    output_img = np.ones((output_size, output_size, 3), dtype=np.uint8) * 255
    center = output_size // 2
    radius = int(output_size * 0.4)  # 球体显示半径

    # 球面映射算法优化 [1,8](@ref)
    # 使用向量化操作提高效率
    y_indices, x_indices = np.indices((output_size, output_size))
    dx = x_indices - center
    dy = y_indices - center
    dist_sq = dx ** 2 + dy ** 2

    # 创建球面区域掩码
    sphere_mask = dist_sq <= radius ** 2

    # 计算球面坐标 [2,7](@ref)
    theta = np.arctan2(dx[sphere_mask], dy[sphere_mask])  # 经度 -π到π
    phi = np.arccos(np.sqrt(dist_sq[sphere_mask]) / radius)  # 纬度 0到π

    # 将球面坐标映射到平面图像坐标 [5](@ref)
    map_x = np.clip(((theta + np.pi) / (2 * np.pi)) * cropped_width, 0, cropped_width - 1).astype(int)
    map_y = np.clip((phi / np.pi) * cropped_height, 0, cropped_height - 1).astype(int)

    # 应用映射
    for i, (y, x) in enumerate(zip(*np.where(sphere_mask))):
        if 0 <= map_y[i] < cropped_height and 0 <= map_x[i] < cropped_width:
            output_img[y, x] = cropped_img[map_y[i], map_x[i]]

    return cropped_img, output_img


def create_3d_sphere_projection(image_path, resolution=100):
    """
    创建3D球面投影可视化 [6](@ref)
    """
    # 读取并处理图像
    img = cv2.imread(image_path)
    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    height, width = img_rgb.shape[:2]

    # 创建球面网格
    phi = np.linspace(0, np.pi, resolution)  # 纬度
    theta = np.linspace(0, 2 * np.pi, 2 * resolution)  # 经度

    phi_grid, theta_grid = np.meshgrid(phi, theta)

    # 球面坐标转笛卡尔坐标 [6](@ref)
    x = np.sin(phi_grid) * np.cos(theta_grid)
    y = np.sin(phi_grid) * np.sin(theta_grid)
    z = np.cos(phi_grid)

    # 将纹理映射到球面
    u = np.clip((theta_grid / (2 * np.pi)) * width, 0, width - 1).astype(int)
    v = np.clip((phi_grid / np.pi) * height, 0, height - 1).astype(int)

    colors = img_rgb[v, u] / 255.0

    return x, y, z, colors


def plot_comparison(original, cropped, sphere, x_3d, y_3d, z_3d, colors_3d):
    """
    绘制对比可视化结果
    """
    fig = plt.figure(figsize=(20, 10))

    # 原始图像
    ax1 = fig.add_subplot(231)
    ax1.imshow(original)
    ax1.set_title('原始图像')
    ax1.axis('off')

    # 裁剪后的图像 (1:2比例)
    ax2 = fig.add_subplot(232)
    ax2.imshow(cropped)
    ax2.set_title(f'裁剪后图像 ({cropped.shape[1]}x{cropped.shape[0]})')
    ax2.axis('off')

    # 球面投影结果
    ax3 = fig.add_subplot(233)
    ax3.imshow(sphere)
    ax3.set_title('球面投影')
    ax3.axis('off')

    # 3D球面可视化
    ax4 = fig.add_subplot(234, projection='3d')
    ax4.plot_surface(x_3d, y_3d, z_3d, facecolors=colors_3d,
                     rstride=1, cstride=1, antialiased=True, shade=False)
    ax4.set_xlabel('X')
    ax4.set_ylabel('Y')
    ax4.set_zlabel('Z')
    ax4.set_title('3D球面可视化')

    # 不同角度的3D视图
    ax5 = fig.add_subplot(235, projection='3d')
    ax5.plot_surface(x_3d, y_3d, z_3d, facecolors=colors_3d,
                     rstride=1, cstride=1, antialiased=True, shade=False, alpha=0.8)
    ax5.view_init(elev=30, azim=45)
    ax5.set_title('旋转视图 (30°, 45°)')

    # 顶视图
    ax6 = fig.add_subplot(236, projection='3d')
    ax6.plot_surface(x_3d, y_3d, z_3d, facecolors=colors_3d,
                     rstride=1, cstride=1, antialiased=True, shade=False, alpha=0.8)
    ax6.view_init(elev=90, azim=0)
    ax6.set_title('顶视图')

    plt.tight_layout()
    plt.show()


# 使用示例
if __name__ == "__main__":
    try:
        # 替换为您的图像路径
        input_image_path = r"C:\Users\23506\Desktop\test1.png"

        print("开始处理图像...")

        # 执行球面映射
        cropped_img, sphere_projection = plane_to_sphere_optimized(input_image_path)

        # 创建3D可视化
        x_3d, y_3d, z_3d, colors_3d = create_3d_sphere_projection(input_image_path)

        # 读取原始图像用于显示
        original_img = cv2.imread(input_image_path)
        original_img = cv2.cvtColor(original_img, cv2.COLOR_BGR2RGB)

        # 绘制结果
        plot_comparison(original_img, cropped_img, sphere_projection,
                        x_3d, y_3d, z_3d, colors_3d)

        # 保存结果
        cv2.imwrite("cropped_1_2_image.jpg", cv2.cvtColor(cropped_img, cv2.COLOR_RGB2BGR))
        cv2.imwrite("sphere_projection.jpg", cv2.cvtColor(sphere_projection, cv2.COLOR_RGB2BGR))

        print("处理完成！")
        print(f"裁剪后尺寸: {cropped_img.shape[1]}x{cropped_img.shape[0]}")
        print(f"球面投影已保存为: sphere_projection.jpg")

    except Exception as e:
        print(f"处理过程中出现错误: {e}")