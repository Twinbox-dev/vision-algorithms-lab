# import cv2
# import numpy as np
# import matplotlib.pyplot as plt
#
# # 创建测试网格图像
# def create_test_grid(size=200):
#     img = np.ones((size, size, 3), dtype=np.uint8) * 255
#
#     # 画网格线
#     for i in range(0, size, 20):
#         cv2.line(img, (i, 0), (i, size), (200, 200, 200), 1)
#         cv2.line(img, (0, i), (size, i), (200, 200, 200), 1)
#
#     # 画坐标轴和标记
#     cv2.line(img, (size // 2, 0), (size // 2, size), (0, 0, 255), 2)  # 垂直红线
#     cv2.line(img, (0, size // 2), (size, size // 2), (255, 0, 0), 2)  # 水平蓝线
#
#     # 标记
#     cv2.putText(img, 'X', (size - 20, size // 2 - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 0, 0), 1)
#     cv2.putText(img, 'Y', (size // 2 + 5, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 1)
#
#     return img
#
#
# # 你的单应性矩阵
# H = np.array([[7.05066603e-01, 9.98719480e-03, 2.43904133e+02],
#               [-1.71910993e-01, 9.10846532e-01, 3.75289837e+01],
#               [-4.95496523e-04, 3.54358400e-06, 1.00000000e+00]])
#
# # 创建测试图像
# test_img = create_test_grid(200)
#
# # 应用变换
# height, width = test_img.shape[:2]
# transformed = cv2.warpPerspective(test_img, H, (500, 300))
#
# # 显示结果
# plt.figure(figsize=(12, 5))
# plt.subplot(1, 2, 1)
# plt.imshow(cv2.cvtColor(test_img, cv2.COLOR_BGR2RGB))
# plt.title('origin')
# plt.axis('off')
#
# plt.subplot(1, 2, 2)
# plt.imshow(cv2.cvtColor(transformed, cv2.COLOR_BGR2RGB))
# plt.title('transformer')
# plt.axis('off')
# plt.show()
#
# # 打印具体效果描述
# print("=== 单应性矩阵效果分析 ===")
# print(f"1. 缩放效果: x方向缩小到{0.705 * 100:.1f}%, y方向缩小到{0.911 * 100:.1f}%")
# print(f"2. 剪切效果: 产生逆时针倾斜（d=-0.172）")
# print(f"3. 平移效果: 向右{243.9:.0f}像素, 向下{37.53:.0f}像素")
# print(f"4. 透视效果: 轻微的上大下小效果（g=-0.0005）")
#
#
# def image_stitching_demo():
#     # 假设img1和img2是你的左右图像
#     img1 = cv2.imread('right_image.jpg')  # 右图
#     img2 = cv2.imread('left_image.jpg')  # 左图
#
#     H_2to1 = np.array([[7.05066603e-01, 9.98719480e-03, 2.43904133e+02],
#                        [-1.71910993e-01, 9.10846532e-01, 3.75289837e+01],
#                        [-4.95496523e-04, 3.54358400e-06, 1.00000000e+00]])
#
#     # 情况1：将左图(img2)变换到右图(img1)的坐标系
#     warped_img2_to_img1 = cv2.warpPerspective(img2, H_2to1,
#                                               (img1.shape[1], img1.shape[0]))
#
#     # 情况2：将右图(img1)变换到左图(img2)的坐标系
#     H_1to2 = np.linalg.inv(H_2to1)
#     warped_img1_to_img2 = cv2.warpPerspective(img1, H_1to2,
#                                               (img2.shape[1], img2.shape[0]))
#
#     return warped_img2_to_img1, warped_img1_to_img2




# import cv2
# import numpy as np
# def apply_homography_with_translation(img, H):
#     """
#     应用单应性变换并自动处理平移，确保图像完全可见
#     """
#     height, width = img.shape[:2]
#
#     # 创建坐标网格
#     rows, cols = np.mgrid[0:height, 0:width].astype(np.float32)
#
#     # 创建齐次坐标
#     ones = np.ones((height, width), dtype=np.float32)
#     homogeneous_coords = np.dstack([cols, rows, ones])
#
#     # 应用单应性变换
#     transformed_coords = np.dot(homogeneous_coords.reshape(-1, 3), H.T)
#     transformed_coords = transformed_coords.reshape(height, width, 3)
#
#     # 转换回笛卡尔坐标
#     map_x = transformed_coords[:, :, 0] / transformed_coords[:, :, 2]
#     map_y = transformed_coords[:, :, 1] / transformed_coords[:, :, 2]
#
#     # 计算变换后图像的边界
#     x_min, y_min = map_x.min(), map_y.min()
#     x_max, y_max = map_x.max(), map_y.max()
#
#     print(f"变换后坐标范围: x[{x_min:.1f}, {x_max:.1f}], y[{y_min:.1f}, {y_max:.1f}]")
#
#     # 如果坐标有负值，需要平移使所有坐标都为非负
#     if x_min < 0 or y_min < 0:
#         # 计算需要的平移量
#         tx = max(0, -x_min)
#         ty = max(0, -y_min) + 100  # 增加100像素的安全 margin
#
#         # 创建平移矩阵
#         T = np.array([[1, 0, tx],
#                       [0, 1, ty],
#                       [0, 0, 1]], dtype=np.float32)
#
#         # 组合变换：先单应性变换，再平移
#         H_combined = T @ H
#
#         # 重新计算映射
#         transformed_coords = np.dot(homogeneous_coords.reshape(-1, 3), H_combined.T)
#         transformed_coords = transformed_coords.reshape(height, width, 3)
#
#         map_x = transformed_coords[:, :, 0] / transformed_coords[:, :, 2]
#         map_y = transformed_coords[:, :, 1] / transformed_coords[:, :, 2]
#
#         # 计算新的输出尺寸
#         new_x_min, new_y_min = map_x.min(), map_y.min()
#         new_x_max, new_y_max = map_x.max(), map_y.max()
#         new_width = int(np.ceil(new_x_max - new_x_min))
#         new_height = int(np.ceil(new_y_max - new_y_min))
#
#         print(f"平移后坐标范围: x[{new_x_min:.1f}, {new_x_max:.1f}], y[{new_y_min:.1f}, {new_y_max:.1f}]")
#         print(f"输出图像尺寸: {new_width}x{new_height}")
#     else:
#         new_width = int(np.ceil(x_max - x_min))
#         new_height = int(np.ceil(y_max - y_min))
#
#     # 创建输出图像
#     output_img = np.zeros((new_height, new_width, 3), dtype=np.uint8)
#
#     # 调整映射坐标（减去最小值，使坐标从0开始）
#     map_x_adjusted = map_x - map_x.min()
#     map_y_adjusted = map_y - map_y.min()
#
#     # 使用remap进行变换
#     transformed_img = cv2.remap(img,
#                                 map_x_adjusted.astype(np.float32),
#                                 map_y_adjusted.astype(np.float32),
#                                 interpolation=cv2.INTER_LINEAR,
#                                 borderMode=cv2.BORDER_CONSTANT,
#                                 borderValue=(0, 0, 0))
#
#     # 将变换后的图像放到正确位置
#     output_img = transformed_img
#
#     return output_img
#
#
# # 使用示例
# img = cv2.imread(r'__Data__/Input/file/16.png')  # 替换为你的图片路径
# if img is None:
#     print("无法读取图像")
#     exit()
#
# # 单应性矩阵
# H = np.array([[7.05066603e-01, 9.98719480e-03, 2.43904133e+01],
#               [-1.71910993e-01, 9.10846532e-01, 3.75289837e+01],
#               [-4.95496523e-04, 3.54358400e-06, 1.00000000e+00]])
# # H = np.linalg.inv(H)
#
# # 应用变换
# result = apply_homography_with_translation(img, H)
#
# # 显示结果
# cv2.imshow('Original Image', img)
# cv2.imshow('Transformed Image (with translation)', result)
# cv2.waitKey(0)
# cv2.destroyAllWindows()
# #
# # # 可选：保存变换后的图像
# # # cv2.imwrite('transformed_image.jpg', transformed_img)




import numpy as np
import cv2

# images = [cv2.imread(r"__Data__\Input\B1.jpg"),cv2.imread(r"__Data__\Input\B2.jpg"),cv2.imread(r"__Data__\Input\B3.jpg")]
images = [cv2.imread(r"C:\Users\23506\Desktop\t_0.jpg"), cv2.imread(r"C:\Users\23506\Desktop\t_1.jpg"),cv2.imread(r"C:\Users\23506\Desktop\t_2.jpg")]

# 从视频流接收图像
# cap = cv2.VideoCapture(0,cv2.CAP_DSHOW)
# while True:
#     ret, frame = cap.read()
#     if cv2.waitKey(1) & 0xFF == ord('q'):
#         cv2.destroyAllWindows()
#         break
#     elif cv2.waitKey(1) & 0xFF == ord(' '):
#         images.append(frame)
#         print(f"已添加图像 {len(images)}")
#     cv2.imshow("Frame", frame)

stitcher = cv2.Stitcher_create(cv2.STITCHER_PANORAMA)
(status, stitched) = stitcher.stitch(images)
cv2.namedWindow("Stitched", cv2.WINDOW_NORMAL)
cv2.imshow("Stitched", stitched)
cv2.imwrite(r"C:\Users\23506\Desktop\result3.png", stitched)
cv2.waitKey(0)
cv2.destroyAllWindows()


