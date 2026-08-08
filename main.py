import cv2
import numpy as np

def create_gradient_img():
    """
    绘制梯度图,彩色
    :return:
    """
    import numpy as np
    img = np.zeros((500, 256, 3), dtype=np.uint8)
    for i in range(255):
        img[:, i] = i
    return img

def create_test_checkerboard(width=800, height=400, square_size=40):
    """创建测试用的棋盘格图像"""
    checkerboard = np.ones((height, width, 3), dtype=np.uint8) * 255

    for i in range(0, width, square_size):
        for j in range(0, height, square_size):
            if ((i // square_size) + (j // square_size)) % 2 == 0:
                checkerboard[j:j + square_size, i:i + square_size] = [0, 0, 0]
    return checkerboard

def python_repl():
    """
    启动Python解释器
    :return:
    """
    while True:
        try:
            cmd = input(">>> ")
            exec(cmd)
        except Exception as e:
            print(f"Error: {e}")

def get_photo(cap,Distortion_correction=False,path_name=None,path=r"__Data/Input"):
    """
    获取照片
    :param cap: 摄像头对象
    :param Distortion_correction: 是否畸变矫正
    :param path_name: 照片名前缀
    :param path: 照片保存路径
    :return: 照片列表
    """
    images = []
    if Distortion_correction:
        width = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
        height = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)
        K = np.array([[800, 0, width/2],
                      [0, 800, height/2],
                      [0, 0, 1]])
        D = np.array([-0.75, -0.1, 0, 0])  # k1, k2, p1, p2
    if path_name:
        import os
        os.makedirs(path, exist_ok=True)
        print(f"照片将保存到: {path} 文件夹")
        print(f"照片名前缀: {path_name} (如 {path_name}1.jpg, {path_name}2.jpg)")
        print("空格键拍照，q键退出")
        photo_count = 0  # 照片计数器

    if not cap.isOpened():
        print("无法打开摄像头")
        return

    while True:
        ret, frame = cap.read()
        if not ret:
            print("无法获取帧")
            break
        # 畸变矫正
        if Distortion_correction:
            frame = cv2.undistort(frame, K, D)
        # 显示摄像头画面
        cv2.imshow('Camera', frame)
        key = cv2.waitKey(1) & 0xFF
        if key == ord(' '):  # 空格键拍照
            if path_name:
                photo_count += 1
                filename = os.path.join(path, f"{path_name}{photo_count}.jpg")
                cv2.imwrite(filename, frame)
                print(f"已保存照片: {filename}")
            images.append(frame)
        elif key == ord('q'):  # q键退出
            if images:
                return images
            print("程序已退出")
            break
    cap.release()
    cv2.destroyAllWindows()

# ======================= 利用createTrackbar创建滑动条并制作一个画板 =======================
"""
img = np.zeros((256, 256, 3), dtype=np.uint8)
cv2.namedWindow('Image',cv2.WINDOW_AUTOSIZE)
cv2.namedWindow("show",cv2.WINDOW_NORMAL)
cv2.createTrackbar('Red', 'Image', 0, 255, lambda x: None)
cv2.createTrackbar('Green', 'Image', 0, 255, lambda x: None)
cv2.createTrackbar('Blue', 'Image', 0, 255, lambda x: None)
cv2.createTrackbar('0:OFF | 1:ON', 'Image', 0, 1, lambda x: None)

while True:
    r = cv2.getTrackbarPos('Red', 'Image')
    g = cv2.getTrackbarPos('Green', 'Image')
    b = cv2.getTrackbarPos('Blue', 'Image')
    s = cv2.getTrackbarPos('0:OFF | 1:ON', 'Image')
    if s == 0:
        img[:] = 0
    else:
        img[:] = [b, g, r]
    cv2.imshow('show', img)
    key = cv2.waitKey(10) & 0xFF
    if key == ord('q'):
        break
cv2.destroyAllWindows()
"""

# ======================= addWeighted操作并利用createTrackbar进行图像光滑转换 =======================
"""
img1 = np.zeros((256, 256, 3), dtype=np.uint8)
img2 = np.ones((256,256,3),dtype=np.uint8)*200
img2[:,50:100,2] = 100
cv2.namedWindow('show',cv2.WINDOW_NORMAL)
cv2.createTrackbar('img2img','show',0,100,lambda x:None)
while True:
    threshold = cv2.getTrackbarPos('img2img','show')/100
    result_img = cv2.addWeighted(img1,threshold,img2,1-threshold,0)
    cv2.imshow('show',result_img)
    key = cv2.waitKey(1) & 0xFF
    if key == ord('q'):
        break
cv2.destroyAllWindows()
"""

# ======================= 使用掩码和位操作对图像进行无缝叠加 =======================
"""
cv2.namedWindow('new',cv2.WINDOW_NORMAL)
img = cv2.imread('__Data__/anesi.jpg')
logo = cv2.imread('__Data__/BGR.png',cv2.IMREAD_GRAYSCALE)
logo = cv2.resize(logo,(img.shape[1],img.shape[0]))
roi = img[0:logo.shape[0],0:logo.shape[1]]
ret,mask = cv2.threshold(logo,150,255,cv2.THRESH_BINARY)
mask_inv = cv2.bitwise_not(mask)
result = cv2.bitwise_and(roi,roi,mask=mask_inv)
img[0:logo.shape[0],0:logo.shape[1]] = result
cv2.imshow('new',img)
cv2.waitKey(0)
cv2.destroyAllWindows()
"""

# ======================= Color_Trace =======================
"""
cap = cv2.VideoCapture(0)
cv2.namedWindow("Frame",cv2.WINDOW_NORMAL)
cv2.createTrackbar('H_LOW', 'Frame', 0, 180, lambda x: None)
cv2.createTrackbar('H_HIGH', 'Frame', 0, 180, lambda x: None)
while cap.isOpened():
    ret,frame = cap.read()
    if ret:
        hsv = cv2.cvtColor(frame,cv2.COLOR_BGR2HSV)
        hl = cv2.getTrackbarPos('H_LOW','Frame')
        hr = cv2.getTrackbarPos('H_HIGH','Frame')
        mask = cv2.inRange(hsv,(hl,50,50),(hr,255,255))
        frame = cv2.bitwise_and(frame,frame,mask = mask)
        cv2.imshow('Frame',frame)
        key = cv2.waitKey(10) & 0xFF
        if key == ord('q'):
            break
cv2.destroyAllWindows()
"""

# ======================= 人脸跟踪级联器 ======================
"""
# 加载Haar级联分类器
face_cascade = cv2.CascadeClassifier('haarcascade_frontalface_default.xml')

# 初始化摄像头
cap = cv2.VideoCapture(1,cv2.CAP_DSHOW)
cv2.namedWindow('Real-time Decoration',cv2.WINDOW_NORMAL) #cv2.WINDOW_AUTOSIZE

while True:
    ret, frame = cap.read()
    if not ret:
        break
    frame = cv2.flip(frame, 1)  # 水平翻转

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    faces = face_cascade.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=5, minSize=(30, 30))

    for (x, y, w, h) in faces:
        # 计算装饰点位置（额头中央）
        center_x = x + w // 2
        center_y = y + 20  # 调整到额头位置
        # 绘制红色圆点
        cv2.rectangle(frame, (x, y), (x + w, y + h), (0, 255, 0), 2)
        cv2.circle(frame, (center_x, center_y), 5, (0, 0, 255), -1)

    frame = cv2.normalize(frame, None, 0, 255, cv2.NORM_MINMAX)
    cv2.imshow('Real-time Decoration', frame)
    if cv2.waitKey(1) & 0xFF == ord('q'):
        break

cap.release()
cv2.destroyAllWindows()
"""

# ======================= 自定义sobel算子实现边缘检测(卷积用以实现差分/偏导) =======================
"""
img = cv2.imread('__Data__/Snipaste_2025-04-30_16-09-38.png')
cv2.namedWindow("gradient",cv2.WINDOW_NORMAL)

x_sobel = np.array([[-1,0,1],
                    [-2,0,2],
                    [-1,0,1]])
y_sobel = np.array([[-1,-2,-1],
                    [0,0,0],
                    [1,2,1]])
def convolve2d(image,sobel_kernel):
    output_w = image.shape[1] - sobel_kernel.shape[1] + 1
    output_h = image.shape[0] - sobel_kernel.shape[0] + 1
    output = np.zeros((output_h,output_w),dtype=np.uint8)
    if len(image.shape) == 3:
        gray = np.dot(image[...,:3],[0.299,0.587,0.114]).astype(np.uint8)
    else:
        gray = image.copy()
    for y in range(output_h):
        for x in range(output_w):
            output[y,x] = np.sum(gray[y:y+sobel_kernel.shape[0],x:x+sobel_kernel.shape[1]]*sobel_kernel)
    return output

x_gradient = convolve2d(img,x_sobel)
y_gradient = convolve2d(img,y_sobel)
gradient = np.sqrt(x_gradient**2 + y_gradient**2)

gradient = (gradient/gradient.max() * 255).astype(np.uint8)
cv2.imshow('gradient',gradient)
cv2.waitKey(0)
cv2.destroyAllWindows()
"""

# ======================= 对图像进行高斯金字塔的构建 =======================
'''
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

image = cv2.imread("__Data__/Input/anesi.jpg", cv2.IMREAD_COLOR)
gaussian_pyramid = build_gaussian_pyramid(image, levels=4)
cv2.imshow("gaussian_pyramid", gaussian_pyramid[0])
cv2.waitKey(0)
for i, layer in enumerate(gaussian_pyramid):
    cv2.imshow(f"Layer {i}", layer)
    cv2.waitKey(0)
'''

# ======================= 对图像进行基于高斯金字塔+拉普拉斯金字塔的重建 =======================
"""
def my_pyrDown(image):
    # 1. 高斯模糊（一般是5*5的服从高斯分布的卷积kernel）
    # 2. 降采样（对第一步得到的图像去除偶数行列,使其像素变为原图的1/4）
    # 3. 将得到的图像返回为image,并添加到pyramid列表中
    # 具体实现如下：
    # :param image:
    # :return:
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
    for _ in range(levels - 1):
        image = my_pyrDown(image)
        pyramid.append(image)
    return pyramid

def build_laplacian_pyramid(gaussian_pyramid):
    pyramid = []
    for i in range(len(gaussian_pyramid)-1, 0, -1):
        # 从顶层开始，逐层pyrUp并计算残差
        upsampled = cv2.pyrUp(gaussian_pyramid[i])
        # 调整尺寸（因为pyrUp可能因奇数尺寸产生1像素偏差）
        h, w = gaussian_pyramid[i-1].shape[:2]
        upsampled = cv2.resize(upsampled, (w, h))
        # 计算拉普拉斯层
        laplacian = cv2.subtract(gaussian_pyramid[i-1], upsampled)
        pyramid.append(laplacian)
    return pyramid[::-1]  # 反转列表，使底层在前

def reconstruct_image(laplacian_pyramid, top_gaussian):
    current = top_gaussian
    for laplacian in reversed(laplacian_pyramid):
        current = cv2.pyrUp(current)
        # 调整尺寸匹配
        h, w = laplacian.shape[:2]
        current = cv2.resize(current, (w, h))
        current = cv2.add(current, laplacian)
    return current


levels = 4
image = cv2.imread("__Data__/stitched.jpg", cv2.IMREAD_COLOR)
gaussian_pyramid = build_gaussian_pyramid(image, levels=levels)
laplacian_pyramid = build_laplacian_pyramid(gaussian_pyramid)
# 从高斯金字塔顶层重建
reconstructed = reconstruct_image(laplacian_pyramid, gaussian_pyramid[-1])
cv2.namedWindow("Reconstructed", cv2.WINDOW_NORMAL)
cv2.imshow("Reconstructed", reconstructed)
cv2.imwrite('reconstructed.jpg', reconstructed)
cv2.waitKey(0)
"""

# ======================= cv2中的绘图方法和事件绑定 =======================
"""
cv2.rectangle(img,(0,0),(200,300),(0,255,0),thickness = -1)
cv2.line(img,(0,0),(500,600),(255,0,0),5)
cv2.circle(img,(900,850),50,(0,0,255),3)
cv2.ellipse(img,(256,600),(100,50),50,0,180,(0,255,0),10)
cv2.putText(img,'OpenCV',(10,200),cv2.FONT_HERSHEY_SIMPLEX,4,(255,255,255),2)
cv2.createTrackbar('Red','show_img',0,255,nothing)
"""

"""
# cv2中的鼠标回调函数
def np_circle(event,x,y,flags,param):
	if event == cv2.EVENT_LBUTTONDBLCLK:
		cv2.circle(np_img,(x,y),50,(0,0,255),5)
np_img = np.ones((512,512,3),np.uint8)
cv2.namedWindow("numpy",cv2.WINDOW_NORMAL)
cv2.setMouseCallback('numpy',np_circle)
event = [i for i in dir(cv2) if 'EVENT' in i]
print(event) 
"""

# =======================[识别手工件个数]=======================
"""
img_ori = cv2.imread('__Data__/Snipaste_2025-04-30_16-09-38.png',cv2.IMREAD_GRAYSCALE)
img = cv2.normalize(img_ori,None,0,255,cv2.NORM_MINMAX)
thresh_img = cv2.adaptiveThreshold(img,255,cv2.ADAPTIVE_THRESH_GAUSSIAN_C,cv2.THRESH_BINARY_INV,9,2)
# threshold本质上是下面的这个numpy函数的低级版
# 复杂条件：120 < 像素值 < 200 时设为150，否则0
# mask_np = np.where((img > 120) & (img < 200), 150, 0).astype(np.uint8) # ( img>120 && img<200 ) ? 150:0

def remove_texture(image):
    # 通过频域滤波去除斜纹背景
    # 傅里叶变换
    dft = np.fft.fft2(image)
    dft_shift = np.fft.fftshift(dft)

    # 创建带阻滤波器（针对斜纹方向）
    rows, cols = image.shape
    crow, ccol = rows // 2, cols // 2
    mask = np.ones((rows, cols), np.uint8)
    cv2.line(mask, (0, crow), (cols, crow), 0, 10)  # 水平线（根据实际斜纹角度调整）
    cv2.line(mask, (ccol, 0), (ccol, rows), 0, 10)  # 垂直线

    # 应用滤波
    fshift = dft_shift * mask
    f_ishift = np.fft.ifftshift(fshift)
    img_back = np.fft.ifft2(f_ishift)
    return np.abs(img_back).astype(np.uint8)

def count_particles():
    img = thresh_img
    img_denoised = cv2.fastNlMeansDenoising(img, h=15)  # 去噪

    # 去除斜纹背景（两种方法备选）
    try:
        img_no_texture = remove_texture(img_denoised)  # 方法1：频域滤波
    except:
        kernel = np.ones((15, 15), np.float32) / 225
        img_no_texture = cv2.filter2D(img_denoised, -1, kernel)  # 方法2：均值滤波

    # 自适应二值化（突出针状粒子）
    binary = cv2.adaptiveThreshold(
        img_no_texture, 255,
        cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
        cv2.THRESH_BINARY_INV,
        blockSize=31,  # 根据粒子大小调整
        C=7
    )

    # 形态学优化（分离粘连粒子）
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    opened = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kernel, iterations=2)

    # 距离变换分水岭算法
    dist_transform = cv2.distanceTransform(opened, cv2.DIST_L2, 5)
    _, sure_fg = cv2.threshold(dist_transform, 0.5 * dist_transform.max(), 255, 0)
    sure_fg = np.uint8(sure_fg)
    unknown = cv2.subtract(opened, sure_fg)

    # 标记连通域
    _, markers = cv2.connectedComponents(sure_fg)
    markers += 1
    markers[unknown == 255] = 0
    markers = cv2.watershed(cv2.cvtColor(img, cv2.COLOR_GRAY2BGR), markers)

    # 
    particle_count = len(np.unique(markers)) - 2  # 排除背景(-1)和边界(1)

    # 在原图上标记结果
    result = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
    result[markers == -1] = [0, 255, 0]  # 绿色边界
    cv2.putText(result, f"Particles: {particle_count}", (30, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 2, (0, 255, 0), 3)

    # 显示处理过程
    plt.figure(figsize=(15, 10))
    plt.subplot(231), plt.imshow(cv2.cvtColor(img_ori,cv2.COLOR_BGR2RGB)), plt.title('Original')
    plt.subplot(232), plt.imshow(img_no_texture, 'gray'), plt.title('No Texture')
    plt.subplot(233), plt.imshow(binary, 'gray'), plt.title('Binary')
    plt.subplot(234), plt.imshow(opened, 'gray'), plt.title('Morphology')
    plt.subplot(235), plt.imshow(dist_transform, 'gray'), plt.title('Distance Transform')
    plt.subplot(236), plt.imshow(cv2.cvtColor(result, cv2.COLOR_BGR2RGB))
    plt.title(f'Final Result: {particle_count} particles')
    plt.tight_layout()
    plt.show()

    return particle_count, result


count, result_img = count_particles()
"""

# =======================[畸变矫正的numpy实现]===================


# 【1】用numpy实现对'照片'的畸变矫正
import numpy as np
import cv2
import matplotlib.pyplot as plt

def apply_distortion(x, y, dist_coeffs):
    """
    应用畸变模型到归一化坐标点(x, y)
    dist_coeffs: [k1, k2, p1, p2, k3]
    参数:
        x (float): 归一化坐标点的x值
        y (float): 归一化坐标点的y值
        dist_coeffs (list): 畸变系数列表 [k1, k2, p1, p2, k3]
    返回:
        tuple: 应用畸变后的坐标 (x_distorted, y_distorted)
    """
    # 将畸变系数解包
    k1, k2, p1, p2, k3 = dist_coeffs
    # 计算r的平方
    r2 = x ** 2 + y ** 2
    # 计算r的四次方
    r4 = r2 ** 2
    # 计算r的六次方
    r6 = r4 * r2

    # 径向畸变因子
    radial_distortion = 1 + k1 * r2 + k2 * r4 + k3 * r6
    # 切向畸变
    tangential_x = 2 * p1 * x * y + p2 * (r2 + 2 * x ** 2)
    tangential_y = p1 * (r2 + 2 * y ** 2) + 2 * p2 * x * y

    # 综合畸变坐标
    x_distorted = x * radial_distortion + tangential_x
    y_distorted = y * radial_distortion + tangential_y

    return x_distorted, y_distorted


def bilinear_interpolation(image, x, y):
    """
    双线性插值实现
    """
    # 图像高度 行  图像宽度 列
    h, w = image.shape[:2]

    # 边界检查
    x = np.clip(x, 0, w - 2)
    y = np.clip(y, 0, h - 2)

    # 整数部分和小数部分
    x0 = np.floor(x).astype(int)
    x1 = x0 + 1
    y0 = np.floor(y).astype(int)
    y1 = y0 + 1

    # 权重
    wa = (x1 - x) * (y1 - y)
    wb = (x1 - x) * (y - y0)
    wc = (x - x0) * (y1 - y)
    wd = (x - x0) * (y - y0)

    # 对每个通道进行插值
    if len(image.shape) == 3:
        interpolated = (
                wa[..., np.newaxis] * image[y0, x0] +
                wb[..., np.newaxis] * image[y1, x0] +
                wc[..., np.newaxis] * image[y0, x1] +
                wd[..., np.newaxis] * image[y1, x1]
        )
    else:
        interpolated = (
                wa * image[y0, x0] +
                wb * image[y1, x0] +
                wc * image[y0, x1] +
                wd * image[y1, x1]
        )

    return interpolated.astype(image.dtype)


def  custom_undistort(distorted_img, camera_matrix, dist_coeffs):
    """
    手动实现图像去畸变
    """
    h, w = distorted_img.shape[:2]

    # 相机内参
    fx, fy = camera_matrix[0, 0], camera_matrix[1, 1]
    cx, cy = camera_matrix[0, 2], camera_matrix[1, 2]

    # 生成目标图像（无畸变）的像素坐标网格
    # u存储列索引  v存储行索引
    u, v = np.meshgrid(np.arange(w), np.arange(h))


    # 步骤1: 将目标图像像素坐标转换到归一化平面
    x_norm = (u - cx) / fx
    y_norm = (v - cy) / fy

    # 步骤2: 应用畸变模型，找到对应原始图像的归一化坐标
    x_dist_norm, y_dist_norm = apply_distortion(x_norm, y_norm, dist_coeffs)

    # 步骤3: 将畸变后的归一化坐标映射回原始图像的像素坐标
    u_dist = x_dist_norm * fx + cx
    v_dist = y_dist_norm * fy + cy
    array = np.stack((u_dist, v_dist), axis=2)
    np.save(r'C:/Users/23506/Desktop/array.npy', array)

    # 步骤4: 使用双线性插值从原始图像获取像素值
    # undistorted_img = np.zeros_like(distorted_img)
    undistorted_img = bilinear_interpolation(distorted_img, u_dist, v_dist)

    return undistorted_img

if __name__ == "__main__":
    # 读取畸变图像
    path = r"C:\\Users\23506\\Desktop\\undistorted.png"
    distorted_img = cv2.imread(path)
    distorted_img = cv2.resize(distorted_img, (1280,720))
    height = distorted_img.shape[0]   # 图像高度 行
    width = distorted_img.shape[1]  # 图像宽度 列

    # 相机参数（需要根据实际标定结果填写）
    camera_matrix = np.array([[800, 0, width//2], [0, 800, height//2], [0, 0, 1]])  # 相机内参矩阵
    dist_coeffs = np.array([-0.21, 0.04, 0, 0, 0])  # k1, k2, p1, p2, k3 畸变系数

    # 手动去畸变
    custom_undistorted = custom_undistort(distorted_img, camera_matrix, dist_coeffs)

    # 与OpenCV结果对比
    opencv_undistorted = cv2.undistort(distorted_img, camera_matrix, dist_coeffs)

    # 显示结果
    plt.figure(figsize=(12, 5))
    plt.subplot(131), plt.imshow(distorted_img), plt.title("origin picture")
    plt.subplot(132), plt.imshow(custom_undistorted), plt.title("undistorted picture")
    plt.subplot(133), plt.imshow(opencv_undistorted), plt.title("opencv undistorted picture")


    plt.show()


'''
# 【3】用numpy实现对'视频'的畸变矫正
import numpy as np
import cv2

def bilinear_interpolation(image, x, y):
    """
    双线性插值实现
    """
    # 图像高度 行  图像宽度 列
    h, w = image.shape[:2]

    # 边界检查
    x = np.clip(x, 0, w - 2)
    y = np.clip(y, 0, h - 2)

    # 整数部分和小数部分
    x0 = np.floor(x).astype(int)
    x1 = x0 + 1
    y0 = np.floor(y).astype(int)
    y1 = y0 + 1

    # 权重
    wa = (x1 - x) * (y1 - y)
    wb = (x1 - x) * (y - y0)
    wc = (x - x0) * (y1 - y)
    wd = (x - x0) * (y - y0)

    # 对每个通道进行插值
    interpolated = (
            wa[..., np.newaxis] * image[y0, x0] +
            wb[..., np.newaxis] * image[y1, x0] +
            wc[..., np.newaxis] * image[y0, x1] +
            wd[..., np.newaxis] * image[y1, x1] )

    return interpolated.astype(image.dtype)

def nearest_interpolation(x, y):
    """
    最邻近插值实现
    """
    # 取整
    x = np.round(x).astype(int)
    y = np.round(y).astype(int)
    # 【IMPORTANT】还未进行越界检测!
    return x, y

if __name__ == "__main__":
    # 获取视频流
    cap = cv2.VideoCapture(0)               # cv2.CAP_DSHOW, cv2.CAP_ANY, cv2.CAP_V4L2
    ret, frame = cap.read()                 # 之后frame将会存储原始有畸变的视频流
    undistorted_frame = np.zeros_like(frame)# 之后undistorted_frame将会存储去畸变后的视频流


    # 相机参数 (根据实际调整数值)
    width = cap.get(cv2.CAP_PROP_FRAME_WIDTH)
    height = cap.get(cv2.CAP_PROP_FRAME_HEIGHT)

    camera_matrix = np.array([[800, 0, width//2], [0, 800, height//2], [0, 0, 1]])  # 相机内参矩阵
    dist_coeffs = np.array([-0.27, 0, 0, 0, 0])  # k1, k2, p1, p2, k3 畸变系数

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

    """ 步骤4: 从原始图像获取像素值,提供了双线性插值和最邻近插值两种方法 """
    x_nearest,y_nearest = nearest_interpolation(u_dist, v_dist)
    array = np.stack((x_nearest,y_nearest), axis=2)

    # np.save(r'C:/Users/23506/Desktop/map.npy', array)

    # 把最后一个维度拼成字符串 "y,x"
    str_xy = array[..., 1].astype(str) + ',' + array[..., 0].astype(str)  # (480, 640)
    np.savetxt(r'__Data__\\FPGA全景会议相机\\十进制可读映射表.txt', str_xy, fmt='%s')  # 每行 640 个 "x,y"
    flat = (array.reshape(-1, 2))[:, ::-1]  # (行*列,2)
    np.savetxt(r'__Data__\\FPGA全景会议相机\\bit_stream.txt', flat, fmt='%03x%03x')  # 两列,用空格分隔
    
    """ 步骤5: 获取视频流并实时处理 """
    while True:
        ret, frame = cap.read()
        if not ret:
            break
        undistorted_frame = frame[y_nearest, x_nearest]
        #undistorted_frame = bilinear_interpolation(frame, u_dist, v_dist)

        cv2.imshow('Video origin', frame)
        cv2.imshow('Video censored', undistorted_frame)
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
    cap.release()
    cv2.destroyAllWindows()
'''

# =======================[图片特征点的提取]===================
'''
# 用opencv提供的ORB,SIFT接口实现的特征点提取
import cv2
import numpy as np

def ORB(images):
        # ORB特征匹配（速度最快）
        orb = cv2.ORB_create(nfeatures=1000)  # 限制特征点数量
        kp1, des1 = orb.detectAndCompute(img1_gray, None)
        kp2, des2 = orb.detectAndCompute(img2_gray, None)

        # 暴力匹配
        bf = cv2.BFMatcher(cv2.NORM_HAMMING, crossCheck=True)
        matches = bf.match(des1, des2)
        print(f"找到 {len(matches)} 个匹配点.")

        # 按距离排序，取前50个最佳匹配
        matches = sorted(matches, key=lambda x: x.distance)[:50]

        # 绘制匹配结果
        result_img = cv2.drawMatches(images[0], kp1, images[1], kp2, matches, None,
                                     flags=cv2.DrawMatchesFlags_NOT_DRAW_SINGLE_POINTS)
        return result_img

def SIFT(images):
    # 使用SIFT检测特征点
    sift = cv2.SIFT_create()
    kp1, des1 = sift.detectAndCompute(img1_gray, None)
    kp2, des2 = sift.detectAndCompute(img2_gray, None)

    # 使用FLANN进行特征匹配
    FLANN_INDEX_KDTREE = 0
    index_params = dict(algorithm=FLANN_INDEX_KDTREE, trees=5)
    search_params = dict(checks=50)
    flann = cv2.FlannBasedMatcher(index_params, search_params)
    matches = flann.knnMatch(des1, des2, k=2)

    # 筛选优质匹配点
    good_matches = []
    for m, n in matches:
        if m.distance < 0.7 * n.distance:
            good_matches.append(m)

    # 使用RANSAC计算单应性矩阵并筛选内点
    pts1 = np.float32([kp1[m.queryIdx].pt for m in good_matches]).reshape(-1, 1, 2)
    pts2 = np.float32([kp2[m.trainIdx].pt for m in good_matches]).reshape(-1, 1, 2)
    H, mask = cv2.findHomography(pts1, pts2, cv2.RANSAC, 5.0)
    inlier_matches = [m for i, m in enumerate(good_matches) if mask[i]]
    print(f"找到 {len(inlier_matches)} 个正确匹配点.")

    # 绘制匹配结果
    matches_mask = mask.ravel().tolist()
    result_img = cv2.drawMatches(images[0], kp1, images[1], kp2, good_matches, None,
                                 matchColor=(0, 255, 0), matchesMask=matches_mask, flags=2)
    return result_img

# 转换为灰度图
images = [cv2.imread(r"C:\\Users\\23506\\Desktop\\0.png"),cv2.imread(r"C:\\Users\\23506\\Desktop\\1.png")]

img1_gray = cv2.cvtColor(images[0], cv2.COLOR_BGR2GRAY)
img2_gray = cv2.cvtColor(images[1], cv2.COLOR_BGR2GRAY)
result_img = ORB(images)
cv2.imshow('Result', result_img)
cv2.waitKey(0)
cv2.destroyAllWindows()
'''


'''
import cv2
import numpy as np

def capture_two_images():
    """捕获视频流并拍摄两张图片"""
    cap = cv2.VideoCapture(0,cv2.CAP_DSHOW)  # 打开默认摄像头
    if not cap.isOpened():
        print("错误：无法打开摄像头")
        return None, None

    # 设置摄像头分辨率
    # cap.set(cv2.CAP_PROP_FRAME_WIDTH, 640)
    # cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 480)

    images = []
    print("按空格键拍摄第一张图片...")

    while True:
        ret, frame = cap.read()
        if not ret:
            print("错误：无法读取视频流")
            break

        cv2.imshow('Camera - Press SPACE to capture', frame)
        key = cv2.waitKey(1) & 0xFF

        if key == ord(' '):  # 空格键拍照
            images.append(frame.copy())
            print(f"已拍摄第 {len(images)} 张图片")

            if len(images) == 2:
                break
        elif key == ord('q'):  # q键退出
            break

    cap.release()
    cv2.destroyAllWindows()
    return images[0], images[1]

def detect_fast_corners(image, threshold=50):
    """
    使用FAST算法检测图像中的角点。

    参数:
        image: 灰度图像 (H, W) 的NumPy数组
        threshold: 判断角点的灰度差异阈值

    返回:
        keypoints: 角点坐标列表 [(y, x), ...]
    """
    height, width = image.shape
    keypoints = []

    # FAST算法关注的圆形邻域的16个点（半径为3）
    circle_offsets = [
        (-3, 0), (-3, 1), (-2, 2), (-1, 3),
        (0, 3), (1, 3), (2, 2), (3, 1),
        (3, 0), (3, -1), (2, -2), (1, -3),
        (0, -3), (-1, -3), (-2, -2), (-3, -1)
    ]

    # 遍历图像中可能成为角点的像素（避免边界）
    for y in range(3, height - 3):
        for x in range(3, width - 3):
            pixel_value = image[y, x].astype(int)
            brighter = 0
            darker = 0

            # 检查圆形上的16个点
            for dy, dx in circle_offsets:
                neighbor_value = image[y + dy, x + dx]
                if neighbor_value > pixel_value + threshold:
                    brighter += 1
                elif neighbor_value < pixel_value - threshold:
                    darker += 1

            # FAST准则：如果连续12个点明显更亮或更暗，则为角点
            if brighter >= 12 or darker >= 12:
                keypoints.append((y, x))
    return keypoints

def generate_brief_descriptor(image, keypoint, num_pairs=256, patch_size=31):
    """
    为单个特征点生成BRIEF描述符。

    参数:
        image: 灰度图像 (H, W) 的NumPy数组
        keypoint: 特征点坐标 (y, x)
        num_pairs: 描述符中随机点对的数量
        patch_size: 邻域大小（必须为奇数）

    返回:
        descriptor: 二进制描述符列表 (0或1)
    """
    y, x = keypoint
    half_size = patch_size // 2

    # 确保邻域不超出图像边界
    if (y - half_size < 0 or y + half_size >= image.shape[0] or
            x - half_size < 0 or x + half_size >= image.shape[1]):
        return None

    descriptor = []
    np.random.seed(42)  # 固定随机种子以确保可重现

    for _ in range(num_pairs):
        # 在邻域内随机选择两个点[
        dy1, dx1 = np.random.randint(-half_size, half_size + 1, 2)
        dy2, dx2 = np.random.randint(-half_size, half_size + 1, 2)

        # 获取两个点的灰度值并比较
        val1 = image[y + dy1, x + dx1]
        val2 = image[y + dy2, x + dx2]
        bit = 1 if val1 < val2 else 0
        descriptor.append(bit)

    return descriptor

def compute_descriptors(image, keypoints):
    """为所有特征点计算描述符"""
    descriptors = []
    valid_keypoints = []

    for kp in keypoints:
        desc = generate_brief_descriptor(image, kp)
        if desc is not None:
            descriptors.append(desc)
            valid_keypoints.append(kp)

    return valid_keypoints, np.array(descriptors)

def match_descriptors(desc1, desc2, max_distance=40):
    """匹配两组描述符"""
    matches = []

    for i, d1 in enumerate(desc1):
        min_dist = float('inf')
        best_idx = -1

        for j, d2 in enumerate(desc2):
            # 计算汉明距离（异或后求和）
            distance = np.sum(d1 != d2)

            if distance < min_dist:
                min_dist = distance
                best_idx = j

        # 如果找到有效匹配且距离小于阈值
        if best_idx != -1 and min_dist <= max_distance:
            matches.append((i, best_idx, min_dist))

    # 按匹配距离排序
    matches.sort(key=lambda x: x[2])
    return matches

def convert_keypoints_format(keypoints):
    """将(y,x)格式的关键点转换为OpenCV的KeyPoint对象格式"""
    cv_keypoints = []
    for kp in keypoints:
        y, x = kp
        # 创建KeyPoint对象，位置为(x,y)，size参数表示关键点邻域直径
        cv_kp = cv2.KeyPoint(x=x, y=y, size=10)
        cv_keypoints.append(cv_kp)
    return cv_keypoints

def main():
    """主函数"""
    print("=== FAST特征点检测与匹配程序 ===")
    img1, img2 = capture_two_images()

    # 2. 转换为灰度图
    gray1 = cv2.cvtColor(img1, cv2.COLOR_BGR2GRAY)
    gray2 = cv2.cvtColor(img2, cv2.COLOR_BGR2GRAY)

    # 3. 检测FAST角点
    kp1 = detect_fast_corners(gray1)
    print(f"在第一张图片中检测到 {len(kp1)} 个角点")
    kp2 = detect_fast_corners(gray2)
    print(f"在第二张图片中检测到 {len(kp2)} 个角点")

    # 4. 计算描述符
    valid_kp1, desc1 = compute_descriptors(gray1, kp1)
    print(f"第一张图片中成功计算 {len(desc1)} 个描述符")
    valid_kp2, desc2 = compute_descriptors(gray2, kp2)
    print(f"第二张图片中成功计算 {len(desc2)} 个描述符")


    # orb = cv2.ORB_create(nfeatures=1000, fastThreshold=50)
    # keypoints1, descriptors1 = orb.detectAndCompute(gray1, None)
    # keypoints2, descriptors2 = orb.detectAndCompute(gray2, None)
    # print(f"图像1检测到 {len(keypoints1)} 个特征点")
    # print(f"图像2检测到 {len(keypoints2)} 个特征点")


    # 5. 匹配描述符
    print("进行特征匹配...")
    matches = match_descriptors(desc1, desc2)
    print(f"找到 {len(matches)} 个匹配对")

    H, status = calculate_homography(valid_kp1, valid_kp2, matches)
    if H is None:
        print("无法计算单应性矩阵，程序结束")
        return

    # 7. 图像拼接[5](@ref)
    print("进行图像拼接...")
    result = stitch_images(img1, img2, H)

    if result is None:
        print("图像拼接失败")
        return

    # 8. 显示拼接结果
    cv2.imshow("拼接结果", result)
    cv2.waitKey(0)
    cv2.destroyAllWindows()

def calculate_homography(keypoints1, keypoints2, matches, min_matches=10):
    """
    计算从图像1到图像2的单应性矩阵

    参数:
        keypoints1: 图像1的关键点列表 [(y,x)]
        keypoints2: 图像2的关键点列表 [(y,x)]
        matches: 匹配对列表 [(idx1, idx2, distance)]
        min_matches: 所需的最小匹配点数

    返回:
        H: 单应性矩阵 (3x3)
        status: RANSAC内点掩码
    """
    if len(matches) < min_matches:
        print(f"匹配点数量不足 {min_matches}，无法计算单应性矩阵")
        return None, None

    # 提取匹配点坐标（注意坐标顺序为 (x,y)）
    src_pts = []
    dst_pts = []

    for match in matches:
        idx1, idx2, _ = match
        y1, x1 = keypoints1[idx1]  # 我们的关键点是(y,x)格式
        y2, x2 = keypoints2[idx2]

        src_pts.append([x1, y1])  # 转换为(x,y)格式
        dst_pts.append([x2, y2])

    src_pts = np.float32(src_pts).reshape(-1, 1, 2)
    dst_pts = np.float32(dst_pts).reshape(-1, 1, 2)

    # 使用RANSAC算法计算单应性矩阵[1,2](@ref)
    H, status = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)

    if H is not None:
        inlier_count = np.sum(status)
        print(f"单应性矩阵计算成功，内点数量: {inlier_count}/{len(matches)}")
    else:
        print("单应性矩阵计算失败")

    return H, status

def stitch_images(img1, img2, H):
    """
    使用单应性矩阵拼接两张图像[5](@ref)

    参数:
        img1: 基准图像（将img2变换到img1的坐标系）
        img2: 待变换图像
        H: 从img1到img2的单应性矩阵

    返回:
        result: 拼接后的图像
    """
    if H is None:
        print("单应性矩阵为空，无法进行图像拼接")
        return None

    h1, w1 = img1.shape[:2]
    h2, w2 = img2.shape[:2]

    # 获取图像1的四个角点[5](@ref)
    pts1 = np.float32([[0, 0], [0, h1], [w1, h1], [w1, 0]]).reshape(-1, 1, 2)

    # 将图像1的角点变换到图像2的坐标系[1](@ref)
    pts1_transformed = cv2.perspectiveTransform(pts1, H)

    # 合并所有角点（图像2的原点角点 + 变换后的图像1角点）
    pts2 = np.float32([[0, 0], [0, h2], [w2, h2], [w2, 0]]).reshape(-1, 1, 2)
    all_pts = np.concatenate((pts2, pts1_transformed), axis=0)

    # 计算拼接后图像的边界[5](@ref)
    [x_min, y_min] = np.int32(all_pts.min(axis=0).ravel() - 0.5)
    [x_max, y_max] = np.int32(all_pts.max(axis=0).ravel() + 0.5)

    # 计算平移变换以调整图像位置[1](@ref)
    translation = np.array([[1, 0, -x_min],
                            [0, 1, -y_min],
                            [0, 0, 1]], dtype=np.float32)

    # 调整单应性矩阵
    H_adjusted = translation.dot(H)

    # 对图像2进行透视变换[2](@ref)
    result_width = x_max - x_min
    result_height = y_max - y_min
    warped_img2 = cv2.warpPerspective(img2, H_adjusted, (result_width, result_height))

    # 将图像1拼接到变换后的图像上[5](@ref)
    result = warped_img2.copy()
    result[-y_min:h1 - y_min, -x_min:w1 - x_min] = img1

    return result

def simple_blend_images(img1, img2, H):
    """
    简单的图像拼接（使用加权融合）
    """
    if H is None:
        return None

    h1, w1 = img1.shape[:2]
    h2, w2 = img2.shape[:2]

    # 直接变换图像2到图像1的坐标系[2](@ref)
    warped_img2 = cv2.warpPerspective(img2, H, (w1 + w2, h1))

    # 创建结果图像
    result = np.zeros((max(h1, warped_img2.shape[0]), w1 + w2, 3), dtype=np.uint8)

    # 放置图像1在左侧
    result[0:h1, 0:w1] = img1

    # 简单的重叠区域融合
    for i in range(warped_img2.shape[1]):
        if i < w1:
            # 重叠区域：加权平均
            alpha = i / w1  # 从左到右渐变
            result[0:h1, i] = cv2.addWeighted(result[0:h1, i], 1 - alpha,
                                              warped_img2[0:h1, i], alpha, 0)
        else:
            # 非重叠区域：直接复制
            result[0:warped_img2.shape[0], i] = warped_img2[:, i]

    return result

if __name__ == "__main__":
    main()
'''

