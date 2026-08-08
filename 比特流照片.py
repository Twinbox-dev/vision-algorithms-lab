import numpy as np
from PIL import Image
import matplotlib.pyplot as plt


def image_to_rgb565_mem(input_image_path, output_mem_path, target_size=(800, 480)):
    """
    将输入图片转换为800x480的RGB565格式，并保存为FPGA可读的mem文件

    参数:
        input_image_path: 输入图片路径
        output_mem_path: 输出mem文件路径
        target_size: 目标尺寸 (宽, 高)
    """

    img = Image.open(input_image_path)
    print(f"原始图片尺寸: {img.size}")
    img_resized = img.resize(target_size, Image.Resampling.LANCZOS)
    print(f"调整后尺寸:   {img_resized.size}")

    # 转换为numpy数组
    img_array = np.array(img_resized)  # 形状: (480, 800, 3)


    # 提取RGB分量
    r = img_array[:, :, 0]  # 红色分量 (0-255)
    g = img_array[:, :, 1]  # 绿色分量 (0-255)
    b = img_array[:, :, 2]  # 蓝色分量 (0-255)

    # RGB888转RGB666: R(5bit) G(6bit) B(5bit)
    # 移位操作：R>>3, G>>2, B>>3
    r_5bit = (r >> 3).astype(np.uint16)  # 取高5位
    g_6bit = (g >> 2).astype(np.uint16)  # 取高6位
    b_5bit = (b >> 3).astype(np.uint16)  # 取高5位

    # 组合成RGB565 (16位)
    rgb565 = ((r_5bit << 11) | (g_6bit << 5) | b_5bit).astype(np.uint16)

    # 展平数组并按行优先顺序排列
    rgb565_flat = rgb565.flatten()  # 默认按行优先 (C顺序)

    ### 保存为mem文件
    def to_16bit_binary(num):
        return format(num, '04x')  # 将数字转换为16位二进制字符串，前面补0

    # 将每个像素值转换为16位二进制字符串
    binary_strings = [to_16bit_binary(pixel) for pixel in rgb565_flat]

    # 保存为文本文件
    with open(output_mem_path, 'w') as f:
        for binary_str in binary_strings:
            f.write(binary_str + '\n')

    print(f"\n\n成功保存mem文件到>: {output_mem_path}")
    print(f"总像素数: {len(rgb565_flat)}")
    print(f"文件大小: {len(rgb565_flat) * 5 /1024/1024:.2f} MB (估计，每行4字符+换行符)\n\n")


def verify_conversion(input_image_path, mem_file_path, target_size=(800, 480)):
    """
    验证转换结果
    """
    # 读取mem文件
    try:
        with open(mem_file_path, 'r') as f:
            data = [line.strip() for line in f if line.strip()]

        # 重新转换为图片验证
        rgb565_reshaped = np.array([int(bin_str, 16) for bin_str in data], dtype=np.uint16)
        rgb565_reshaped = rgb565_reshaped.reshape(target_size[1], target_size[0])

        # RGB565转回RGB888用于显示
        r_5bit = (rgb565_reshaped >> 11) & 0x1F
        g_6bit = (rgb565_reshaped >> 5) & 0x3F
        b_5bit = rgb565_reshaped & 0x1F

        # 扩展到8位
        r_8bit = (r_5bit << 3) | (r_5bit >> 2)
        g_8bit = (g_6bit << 2) | (g_6bit >> 4)
        b_8bit = (b_5bit << 3) | (b_5bit >> 2)

        reconstructed_img = np.stack([r_8bit, g_8bit, b_8bit], axis=2).astype(np.uint8)

        # 显示原图和重建图对比
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

        original_img = Image.open(input_image_path).convert('RGB')
        ax1.imshow(original_img)
        ax1.set_title('origin_picture')
        ax1.axis('off')

        ax2.imshow(reconstructed_img)
        ax2.set_title('RGB565')
        ax2.axis('off')

        plt.tight_layout()
        plt.show()

    except Exception as e:
        print(f"验证失败: {e}")



if __name__ == "__main__":
    # 配置输入输出路径
    input_image = r"C:\Users\23506\Desktop\Clip_20251209_131236.png" # 替换为图片路径
    output_mem = r"D:/Chrome_Install/__Tools__/Gowin_FPGA/FPGA_Project/img_to_lcd/image_data.mem"

    # 执行转换( 图片 --> RGB565 --> .mem文件 )
    image_to_rgb565_mem(input_image, output_mem)

    # 验证转换结果
    verify_conversion(input_image, output_mem)

    # 显示mem文件前几行内容
    print(f"\nmem文件前10行内容:")
    with open(output_mem, 'r') as f:
        for i, line in enumerate(f):
            if i < 10:
                binary_str = line.strip()
                hex_val = hex(int(binary_str, 16))[2:].zfill(4).upper()
                print(f"行 {i + 1}: {binary_str} (0x{hex_val})")
            else:
                break