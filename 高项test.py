import cv2
import numpy as np
import matplotlib.pyplot as plt
import scipy.signal as signal

def find_valley_patterns(array, min_duration=3, max_duration=20, min_diff=5, max_diff=100):
    """
    在数组中查找符合要求的谷形模式（高→低→高）

    参数:
        array: 输入数组
        min_duration: 最小持续长度（默认3）
        max_duration: 最大持续长度（默认20）
        min_diff: 最小差值限制（默认5），小于此值的模式会被过滤
        max_diff: 最大差值限制（默认100），大于此值的模式会被过滤

    返回:
        列表，每个元素是一个元组 (peak_start, valley, peak_end)
    """
    patterns = []
    n = len(array)
    i = 0

    while i < n - 4:  # 至少需要5个点才能形成完整模式
        # 寻找峰值点（局部最大值）
        if i > 0 and array[i] >= array[i - 1] and i < n - 1 and array[i] >= array[i + 1]:
            peak_start = i
            valley = None

            # 从峰值点开始寻找下降阶段
            j = peak_start
            descent_length = 0

            # 检查下降阶段
            while j < n - 1 and array[j] >= array[j + 1] and descent_length < max_duration:
                j += 1
                descent_length += 1

            # 如果下降阶段太短（少于min_duration），跳过
            if descent_length < min_duration:
                i += 1
                continue

            # 记录谷底位置
            valley = j

            # 从谷底开始寻找上升阶段
            k = valley
            ascent_length = 0

            # 检查上升阶段
            while k < n - 1 and array[k] <= array[k + 1] and ascent_length < max_duration:
                k += 1
                ascent_length += 1

            # 如果上升阶段太短（少于min_duration），跳过
            if ascent_length < min_duration:
                i = valley + 1
                continue

            # 检查上升阶段后是否到达峰值
            if k < n - 1 and array[k] >= array[k + 1]:  # 找到下一个峰值
                peak_end = k

                # 计算峰值和谷值之间的差异
                start_val = array[peak_start]
                valley_val = array[valley]
                end_val = array[peak_end]

                # 计算下降和上升的幅度
                descent_diff = start_val - valley_val
                ascent_diff = end_val - valley_val

                # 检查差异是否在指定范围内
                if descent_diff < min_diff or descent_diff > max_diff or ascent_diff < min_diff or ascent_diff > max_diff:
                    i = valley + 1
                    continue

                # 验证这是一个有效的模式
                if (descent_length >= min_duration and descent_length <= max_duration and
                        ascent_length >= min_duration and ascent_length <= max_duration):

                    patterns.append({
                        'start': peak_start,
                        'valley': valley,
                        'end': peak_end,
                        'descent_length': descent_length,
                        'ascent_length': ascent_length,
                        'depth': descent_diff,  # 下降深度
                        'height': ascent_diff  # 上升高度
                    })

                    i = peak_end  # 从当前模式结束处继续搜索
                else:
                    i = valley + 1
            else:
                i = valley + 1
        else:
            i += 1
    return patterns

def find_peak_patterns(array, min_duration=3, max_duration=20, min_diff=5, max_diff=100):
    """
    在数组中查找符合要求的峰形模式（低→高→低）

    参数:
        array: 输入数组
        min_duration: 最小持续长度（默认3）
        max_duration: 最大持续长度（默认20）
        min_diff: 最小差值限制（默认5），小于此值的模式会被过滤
        max_diff: 最大差值限制（默认100），大于此值的模式会被过滤

    返回:
        列表，每个元素是一个字典，包含模式的详细信息
    """
    patterns = []
    n = len(array)
    i = 0

    while i < n - 4:  # 至少需要5个点才能形成完整模式
        # 寻找谷底点（局部最小值）
        if i > 0 and array[i] <= array[i - 1] and i < n - 1 and array[i] <= array[i + 1]:
            valley_start = i
            peak = None

            # 从谷底点开始寻找上升阶段
            j = valley_start
            ascent_length = 0

            # 检查上升阶段
            while j < n - 1 and array[j] <= array[j + 1] and ascent_length < max_duration:
                j += 1
                ascent_length += 1

            # 如果上升阶段太短（少于min_duration），跳过
            if ascent_length < min_duration:
                i += 1
                continue

            # 记录峰值位置
            peak = j

            # 从峰值开始寻找下降阶段
            k = peak
            descent_length = 0

            # 检查下降阶段
            while k < n - 1 and array[k] >= array[k + 1] and descent_length < max_duration:
                k += 1
                descent_length += 1

            # 如果下降阶段太短（少于min_duration），跳过
            if descent_length < min_duration:
                i = peak + 1
                continue

            # 检查下降阶段后是否到达谷底
            if k < n - 1 and array[k] <= array[k + 1]:  # 找到下一个谷底
                valley_end = k

                # 计算谷值和峰值之间的差异
                start_val = array[valley_start]
                peak_val = array[peak]
                end_val = array[valley_end]

                # 计算上升和下降的幅度
                ascent_diff = peak_val - start_val
                descent_diff = peak_val - end_val

                # 检查差异是否在指定范围内
                if ascent_diff < min_diff or ascent_diff > max_diff or descent_diff < min_diff or descent_diff > max_diff:
                    i = peak + 1
                    continue

                # 验证这是一个有效的模式
                if (ascent_length >= min_duration and ascent_length <= max_duration and
                        descent_length >= min_duration and descent_length <= max_duration):

                    patterns.append({
                        'start': valley_start,
                        'peak': peak,
                        'end': valley_end,
                        'ascent_length': ascent_length,
                        'descent_length': descent_length,
                        'height': ascent_diff,  # 上升高度
                        'depth': descent_diff  # 下降深度
                    })

                    i = valley_end  # 从当前模式结束处继续搜索
                else:
                    i = peak + 1
            else:
                i = peak + 1
        else:
            i += 1

    return patterns

def visualize_patterns(array, patterns, pattern_type='valley'):
    """
    可视化检测到的模式

    参数:
        array: 原始数组
        patterns: 检测到的模式列表
        pattern_type: 模式类型 ('valley' 或 'peak')
    """
    plt.figure(figsize=(15, 8))

    # 绘制原始数组
    plt.plot(array, 'r-', linewidth=1, alpha=0.7, label='Original Array')

    # 用不同颜色标记检测到的模式
    colors = ['red', 'green', 'orange', 'purple', 'brown']

    for idx, pattern in enumerate(patterns):
        color = colors[idx % len(colors)]

        if pattern_type == 'valley':
            # 标记谷形模式
            x_points = [pattern['start'], pattern['valley'], pattern['end']]
            y_points = [array[pattern['start']], array[pattern['valley']], array[pattern['end']]]

            # 连接线
            x_line = list(range(pattern['start'], pattern['end'] + 1))
            y_line = array[pattern['start']:pattern['end'] + 1]

            plt.plot(x_line, y_line, color=color, linewidth=2, alpha=0.8)
            plt.scatter(x_points, y_points, color=color, s=100, zorder=5)

            # 标记点
            plt.text(pattern['start'], array[pattern['start']], 'P1',
                     ha='center', va='bottom', fontweight='bold')
            plt.text(pattern['valley'], array[pattern['valley']], 'V',
                     ha='center', va='top', fontweight='bold')
            plt.text(pattern['end'], array[pattern['end']], 'P2',
                     ha='center', va='bottom', fontweight='bold')

        else:  # peak模式
            # 标记峰形模式
            x_points = [pattern['start'], pattern['peak'], pattern['end']]
            y_points = [array[pattern['start']], array[pattern['peak']], array[pattern['end']]]

            # 连接线
            x_line = list(range(pattern['start'], pattern['end'] + 1))
            y_line = array[pattern['start']:pattern['end'] + 1]

            plt.plot(x_line, y_line, color=color, linewidth=2, alpha=0.8)
            plt.scatter(x_points, y_points, color=color, s=100, zorder=5)

            # 标记点
            plt.text(pattern['start'], array[pattern['start']], 'V1',
                     ha='center', va='top', fontweight='bold')
            plt.text(pattern['peak'], array[pattern['peak']], 'P',
                     ha='center', va='bottom', fontweight='bold')
            plt.text(pattern['end'], array[pattern['end']], 'V2',
                     ha='center', va='top', fontweight='bold')

        # 显示模式信息
        info_y = max(array) * 0.9 - idx * (max(array) * 0.1)
        plt.text(pattern['valley'] if pattern_type == 'valley' else pattern['peak'],
                 info_y, f'Pattern {idx + 1}', ha='center', fontsize=9,
                 bbox=dict(boxstyle='round,pad=0.3', facecolor='yellow', alpha=0.5))

    plt.xlabel('Index')
    plt.ylabel('Value')
    plt.title(f'Detected {pattern_type.capitalize()} Patterns (Total: {len(patterns)})')
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.show()

def find_overlap_patterns(valley_patterns, peak_patterns):
    """
    联合山谷模式和山峰模式的检测结果，找出重叠部分

    参数:
        valley_patterns: 山谷模式列表，每个元素是字典
        peak_patterns: 山峰模式列表，每个元素是字典

    返回:
        元组列表，每个元组 (start_index, end_index) 表示重叠部分
    """
    overlaps = []

    # 将山谷模式按起始位置排序
    sorted_valleys = sorted(valley_patterns, key=lambda x: x['start'])
    # 将山峰模式按起始位置排序
    sorted_peaks = sorted(peak_patterns, key=lambda x: x['start'])

    valley_idx = 0
    peak_idx = 0

    while valley_idx < len(sorted_valleys) and peak_idx < len(sorted_peaks):
        valley = sorted_valleys[valley_idx]
        peak = sorted_peaks[peak_idx]

        valley_start = valley['start']
        valley_end = valley['end']
        peak_start = peak['start']
        peak_end = peak['end']

        # 检查是否有重叠
        overlap_start = max(valley_start, peak_start)
        overlap_end = min(valley_end, peak_end)

        if overlap_start <= overlap_end:  # 有重叠
            # 找出完整的重叠区域
            # 从重叠开始，向后扩展，直到没有重叠
            current_start = overlap_start
            current_end = overlap_end

            # 尝试向后扩展重叠区域
            v_idx = valley_idx
            p_idx = peak_idx

            while v_idx < len(sorted_valleys) and p_idx < len(sorted_peaks):
                v = sorted_valleys[v_idx]
                p = sorted_peaks[p_idx]

                v_start = v['start']
                v_end = v['end']
                p_start = p['start']
                p_end = p['end']

                # 检查当前模式是否与现有重叠区域有重叠
                if (max(v_start, p_start) <= min(v_end, p_end)):
                    # 扩展重叠区域
                    current_start = min(current_start, max(v_start, p_start))
                    current_end = max(current_end, min(v_end, p_end))
                    v_idx += 1
                    p_idx += 1
                else:
                    # 没有重叠了，结束当前重叠区域
                    break

            overlaps.append((current_start, current_end))

            # 移动到下一个未处理的模式
            valley_idx = v_idx
            peak_idx = p_idx
        else:
            # 没有重叠，移动到下一个可能的模式
            if valley_start < peak_start:
                valley_idx += 1
            else:
                peak_idx += 1

    return overlaps

def find_overlap_patterns_1(valley_patterns, peak_patterns, window_size=50):
    """
    联合山谷模式和山峰模式的检测结果，找出重叠部分
    如果没有重叠，则返回单个模式的中间部分

    参数:
        valley_patterns: 山谷模式列表，每个元素是字典
        peak_patterns: 山峰模式列表，每个元素是字典
        window_size: 返回的中间区域大小（像素数），默认50像素

    返回:
        元组列表，每个元组 (start_index, end_index) 表示重要区域
    """
    overlaps = []

    # 将山谷模式按起始位置排序
    sorted_valleys = sorted(valley_patterns, key=lambda x: x['start'])
    # 将山峰模式按起始位置排序
    sorted_peaks = sorted(peak_patterns, key=lambda x: x['start'])

    valley_idx = 0
    peak_idx = 0

    while valley_idx < len(sorted_valleys) and peak_idx < len(sorted_peaks):
        valley = sorted_valleys[valley_idx]
        peak = sorted_peaks[peak_idx]

        valley_start = valley['start']
        valley_end = valley['end']
        peak_start = peak['start']
        peak_end = peak['end']

        # 检查是否有重叠
        overlap_start = max(valley_start, peak_start)
        overlap_end = min(valley_end, peak_end)

        if overlap_start <= overlap_end:  # 有重叠
            # 找出完整的重叠区域
            # 从重叠开始，向后扩展，直到没有重叠
            current_start = overlap_start
            current_end = overlap_end

            # 尝试向后扩展重叠区域
            v_idx = valley_idx
            p_idx = peak_idx

            while v_idx < len(sorted_valleys) and p_idx < len(sorted_peaks):
                v = sorted_valleys[v_idx]
                p = sorted_peaks[p_idx]

                v_start = v['start']
                v_end = v['end']
                p_start = p['start']
                p_end = p['end']

                # 检查当前模式是否与现有重叠区域有重叠
                if (max(v_start, p_start) <= min(v_end, p_end)):
                    # 扩展重叠区域
                    current_start = min(current_start, max(v_start, p_start))
                    current_end = max(current_end, min(v_end, p_end))
                    v_idx += 1
                    p_idx += 1
                else:
                    # 没有重叠了，结束当前重叠区域
                    break

            overlaps.append((current_start, current_end))

            # 移动到下一个未处理的模式
            valley_idx = v_idx
            peak_idx = p_idx
        else:
            # 没有重叠，移动到下一个可能的模式
            if valley_start < peak_start:
                valley_idx += 1
            else:
                peak_idx += 1

    # 如果没有重叠，但存在模式
    if not overlaps and (valley_patterns or peak_patterns):
        if valley_patterns and peak_patterns:
            # 两个都非空，返回各自的中间区域
            for pattern in valley_patterns + peak_patterns:
                pattern_len = pattern['end'] - pattern['start']
                half_window = min(window_size // 2, pattern_len // 2)
                center = (pattern['start'] + pattern['end']) // 2
                start_idx = max(0, center - half_window)
                end_idx = center + half_window
                overlaps.append((start_idx, end_idx))
        elif valley_patterns:
            # 只有山谷模式
            pattern = valley_patterns[0]  # 返回第一个模式
            pattern_len = pattern['end'] - pattern['start']
            half_window = min(window_size // 2, pattern_len // 2)
            center = (pattern['start'] + pattern['end']) // 2
            start_idx = max(0, center - half_window)
            end_idx = center + half_window
            overlaps.append((start_idx, end_idx))
        elif peak_patterns:
            # 只有山峰模式
            pattern = peak_patterns[0]  # 返回第一个模式
            pattern_len = pattern['end'] - pattern['start']
            half_window = min(window_size // 2, pattern_len // 2)
            center = (pattern['start'] + pattern['end']) // 2
            start_idx = max(0, center - half_window)
            end_idx = center + half_window
            overlaps.append((start_idx, end_idx))

    return overlaps

def convolve(img):
    vertical_kernel = np.array([
        [-3, -10, -3],
        [ 0,   0,  0],
        [ 3,  10,  3]
    ])
    conv_vertical = signal.convolve2d(img, vertical_kernel, mode='same', boundary='symm')
    # conv_vertical_normalized = cv2.normalize(conv_vertical, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
    return conv_vertical

def grouped_horizontal_sum(img, group_size=3):
    """
    横向像素分组总和计算
    """
    # 获取图像尺寸
    height, width = img.shape
    print(f"图像尺寸: {width}×{height}")

    # 计算可以完整分组的数量
    num_groups = height // group_size

    # 计算每三行的像素总和
    group_sums = []
    for i in range(num_groups):
        start_row = i * group_size
        end_row = (i + 1) * group_size
        # 计算三行的总像素值
        group_sum = 0
        for j in range(start_row, end_row):
            group_sum += np.sum(img[j, :])
        # 计算平均值
        group_avg = group_sum // (group_size * width)
        group_sums.append(group_avg)

    # 处理剩余行（如果总行数不是3的倍数）
    if height % group_size != 0:
        start_row = num_groups * group_size
        remaining_rows = height - start_row
        remaining_sum = 0
        for j in range(start_row, height):
            remaining_sum += np.sum(img[j, :])
        remaining_avg = remaining_sum // (remaining_rows * width)
        group_sums.append(remaining_avg)
    return cv2.normalize(np.array(group_sums), None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)


def draw(img,group_sums):
    # 绘制结果
    plt.figure(figsize=(12, 6))

    # 子图1: 卷积后图像
    plt.subplot(1, 2, 1)
    plt.imshow(img, cmap='gray')
    plt.title('vertical kernel image')
    plt.xlabel('width')
    plt.ylabel('height')

    # 子图2: 横向像素总和（每三行）
    plt.subplot(1, 2, 2)
    plt.plot(group_sums, 'r-', linewidth=1)

    plt.title(f'horizontal pixel sum')
    plt.xlabel(f'group index ')
    plt.ylabel(f'pixel sum')
    plt.grid(True, alpha=0.5)

    # 添加坐标线
    plt.axhline(y=0, color='black', linewidth=0.5)
    plt.axvline(x=0, color='black', linewidth=0.5)

    plt.tight_layout()
    plt.show()

def visualize_patterns(array, patterns, pattern_type='valley'):
    """
    可视化检测到的模式

    参数:
        array: 原始数组
        patterns: 检测到的模式列表
        pattern_type: 模式类型 ('valley' 或 'peak')
    """
    plt.figure(figsize=(15, 8))

    # 绘制原始数组
    plt.plot(array, 'r-', linewidth=1, alpha=0.7, label='Original Array')

    # 用不同颜色标记检测到的模式
    colors = ['red', 'green', 'orange', 'purple', 'brown']

    for idx, pattern in enumerate(patterns):
        color = colors[idx % len(colors)]

        if pattern_type == 'valley':
            # 标记谷形模式
            x_points = [pattern['start'], pattern['valley'], pattern['end']]
            y_points = [array[pattern['start']], array[pattern['valley']], array[pattern['end']]]

            # 连接线
            x_line = list(range(pattern['start'], pattern['end'] + 1))
            y_line = array[pattern['start']:pattern['end'] + 1]

            plt.plot(x_line, y_line, color=color, linewidth=2, alpha=0.8)
            plt.scatter(x_points, y_points, color=color, s=100, zorder=5)

            # 标记点
            plt.text(pattern['start'], array[pattern['start']], 'P1',
                     ha='center', va='bottom', fontweight='bold')
            plt.text(pattern['valley'], array[pattern['valley']], 'V',
                     ha='center', va='top', fontweight='bold')
            plt.text(pattern['end'], array[pattern['end']], 'P2',
                     ha='center', va='bottom', fontweight='bold')

        else:  # peak模式
            # 标记峰形模式
            x_points = [pattern['start'], pattern['peak'], pattern['end']]
            y_points = [array[pattern['start']], array[pattern['peak']], array[pattern['end']]]

            # 连接线
            x_line = list(range(pattern['start'], pattern['end'] + 1))
            y_line = array[pattern['start']:pattern['end'] + 1]

            plt.plot(x_line, y_line, color=color, linewidth=2, alpha=0.8)
            plt.scatter(x_points, y_points, color=color, s=100, zorder=5)

            # 标记点
            plt.text(pattern['start'], array[pattern['start']], 'V1',
                     ha='center', va='top', fontweight='bold')
            plt.text(pattern['peak'], array[pattern['peak']], 'P',
                     ha='center', va='bottom', fontweight='bold')
            plt.text(pattern['end'], array[pattern['end']], 'V2',
                     ha='center', va='top', fontweight='bold')

        # 显示模式信息
        info_y = max(array) * 0.9 - idx * (max(array) * 0.1)
        plt.text(pattern['valley'] if pattern_type == 'valley' else pattern['peak'],
                 info_y, f'Pattern {idx + 1}', ha='center', fontsize=9,
                 bbox=dict(boxstyle='round,pad=0.3', facecolor='yellow', alpha=0.5))

    plt.xlabel('Index')
    plt.ylabel('Value')
    plt.title(f'Detected {pattern_type.capitalize()} Patterns (Total: {len(patterns)})')
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.show()


if __name__ == "__main__":
    """
    可调参数:
    - group_size: 分组大小，默认3
    - min_duration: 最小持续模式持续步长，默认3
    - max_duration: 最大持续模式持续步长，默认20
    - 0101 0001 0111
    """
    img_gray = cv2.imread(r"D:\python\Projects\Computer_Vision\__Data__\High_Project\Image__2025-11-12__19-04-47.jpg",cv2.IMREAD_GRAYSCALE)
    img_gray_normalize = cv2.normalize(img_gray, None, 0, 255, cv2.NORM_MINMAX, dtype=cv2.CV_8U)
    img_conv_vertical = convolve(img_gray_normalize)
    result = grouped_horizontal_sum(img_conv_vertical, group_size=3)
    draw(img_conv_vertical,result)


    a = find_peak_patterns(result, 4, 8,5,50)
    b = find_valley_patterns(result, 4, 8,5,50)
    visualize_patterns(result, a, pattern_type='peak')
    visualize_patterns(result, b, pattern_type='valley')
    print(find_overlap_patterns_1(a,b))
    result = find_overlap_patterns(a,b)[0]
    cv2.line(img_gray, (1, result[0]*3), (img_gray.shape[1]-1, result[0]*3), (0, 255, 0), 3)
    cv2.line(img_gray, (1, result[1]*3), (img_gray.shape[1]-1, result[1]*3), (0, 255, 0), 3)
    cv2.imshow('img', img_gray)
    cv2.waitKey(0)
    cv2.destroyAllWindows()



