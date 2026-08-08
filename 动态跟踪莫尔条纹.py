import cv2
import numpy as np
from enum import Enum, auto
from dataclasses import dataclass
from typing import Tuple, Optional, List, Dict, Any
import math
import threading
from scipy import signal
from scipy.fft import fft, fftfreq
import matplotlib.pyplot as plt
import queue

# ==================== 自动测算条纹位移 ================
reset = True
# ==================== 数据类型定义 ====================
class ColorMode(Enum):
    BGR = auto()
    GRAY = auto()
    HSV = auto()


class DrawingTool(Enum):
    RECTANGLE = auto()
    CIRCLE = auto()
    LINE = auto()


@dataclass
class MouseState:
    left_down: bool = False
    right_down: bool = False
    start_pos: Tuple[int, int] = (-1, -1)
    current_pos: Tuple[int, int] = (-1, -1)
    distance: Optional[float] = None


# ==================== 绘图策略接口 ====================
class DrawingStrategy:
    def draw(self, frame: np.ndarray, mouse: MouseState) -> np.ndarray:
        raise NotImplementedError

    def calculate_distance(self, start: Tuple[int, int], end: Tuple[int, int]) -> float:
        return math.sqrt((end[0] - start[0]) ** 2 + (end[1] - start[1])** 2)

class RectangleDrawer(DrawingStrategy):
    def draw(self, frame, mouse):
        if mouse.left_down and mouse.start_pos != (-1, -1):
            cv2.rectangle(frame, mouse.start_pos, mouse.current_pos, (0, 255, 0), 2)
            mouse.distance = self.calculate_distance(mouse.start_pos, mouse.current_pos)
            self._draw_position_info(frame, mouse)
        return frame

    def _draw_position_info(self, frame, mouse):
        info = f"Start: {mouse.start_pos} | Current: {mouse.current_pos} | Distance: {mouse.distance:.2f}px"
        cv2.putText(frame, info, (10, frame.shape[0] - 20),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 1)

class CircleDrawer(DrawingStrategy):
    def draw(self, frame, mouse):
        if mouse.left_down and mouse.start_pos != (-1, -1):
            radius = int(self.calculate_distance(mouse.start_pos, mouse.current_pos))
            mouse.distance = radius
            cv2.circle(frame, mouse.start_pos, radius, (255, 0, 0), 2)
            info = f"Center: {mouse.start_pos} | Radius: {radius}px"
            cv2.putText(frame, info, (10, frame.shape[0] - 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (255, 0, 0), 1)
        return frame

class LineDrawer(DrawingStrategy):
    def draw(self, frame, mouse):
        if mouse.left_down and mouse.start_pos != (-1, -1):
            mouse.distance = self.calculate_distance(mouse.start_pos, mouse.current_pos)
            cv2.line(frame, mouse.start_pos, mouse.current_pos, (0, 0, 255), 2)
            info = f"Start: {mouse.start_pos} | End: {mouse.current_pos} | Length: {mouse.distance:.1f}px"
            cv2.putText(frame, info, (10, frame.shape[0] - 20),
                        cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
        return frame

# ==================== 截图窗口直线绘制器 ====================
class CaptureWindow(threading.Thread):
    def __init__(self, window_name: str, frame: np.ndarray):
        super().__init__(daemon=True)
        self.window_name = window_name
        self.original_frame = frame.copy()
        self.current_frame = frame.copy()
        self.start_pos = (-1, -1)
        self.end_pos = (-1, -1)
        self.drawing = False
        self.running = True
        self.lock = threading.Lock()

    def run(self):
        cv2.namedWindow(self.window_name, cv2.WINDOW_AUTOSIZE)
        cv2.setMouseCallback(self.window_name, self._handle_mouse_event)

        while self.running:
            with self.lock:
                display_frame = self.current_frame.copy()
                if self.start_pos != (-1, -1) and self.end_pos != (-1, -1):
                    cv2.line(display_frame, self.start_pos, self.end_pos, (0, 255, 255), 2)
                    info = f"Start: {self.start_pos} | End: {self.end_pos}"
                    cv2.putText(display_frame, info, (10, 30),
                                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)

            cv2.imshow(self.window_name, display_frame)

            # 等待按键或窗口关闭
            key = cv2.waitKey(30)
            if key == ord('q') or cv2.getWindowProperty(self.window_name, cv2.WND_PROP_VISIBLE) < 1:
                self.running = False

        cv2.destroyWindow(self.window_name)

    def _handle_mouse_event(self, event, x, y, flags, param):
        with self.lock:
            if event == cv2.EVENT_LBUTTONDOWN:
                self.drawing = True
                self.start_pos = (x, y)
                self.end_pos = (x, y)
                self.current_frame = self.original_frame.copy()

            elif event == cv2.EVENT_MOUSEMOVE:
                if self.drawing:
                    self.end_pos = (x, y)

            elif event == cv2.EVENT_LBUTTONUP:
                self.drawing = False
                self.end_pos = (x, y)
                distance = math.sqrt((self.start_pos[0] - self.end_pos[0]) ** 2 + (
                            self.start_pos[1] - self.end_pos[1]) ** 2)
                print(f"[Start: {self.start_pos}, End: {self.end_pos}, Distance:{distance:.2f}]")

# ==================== Matplotlib绘图线程 ====================
class PlotThread(threading.Thread):
    def __init__(self):
        super().__init__(daemon=True)
        self.plot_queue = queue.Queue()
        self.running = True
        self.last_period = 0
        self.last_threshold = 0.0

    def run(self):
        while self.running:
            try:
                # 非阻塞获取绘图任务
                plot_func, period, threshold = self.plot_queue.get(timeout=0.1)
                self.last_period = period
                self.last_threshold = threshold
                plot_func()
                plt.show(block=True)  # 阻塞直到窗口关闭
                self.plot_queue.task_done()
            except queue.Empty:
                continue

    def add_plot_task(self, plot_func, period, threshold):
        self.plot_queue.put((plot_func, period, threshold))

    def stop(self):
        self.running = False

# ==================== 条纹分析器 ====================
class StripeAnalyzer:
    @staticmethod
    def analyze(frame: np.ndarray, plot_thread: PlotThread) -> Dict[str, Any]:
        """分析图像中的条纹模式"""
        # 1. 预处理
        img = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        red_channel = img[:, :, 0]
        red_channel = cv2.normalize(red_channel, None, 0, 255, cv2.NORM_MINMAX)

        # 2. 垂直卷积核
        kernel_height, kernel_width = 8, 3
        vertical_kernel = np.zeros((kernel_height, kernel_width))
        vertical_kernel[:, 1] = 3        # 中心列强化
        vertical_kernel[:, [0, 2]] = -1  # 边缘列抑制

        # 3. 执行垂直卷积
        conv_vertical = signal.convolve2d(red_channel, vertical_kernel, mode='same', boundary='symm')
        conv_vertical = conv_vertical[:, 10:-10]  # 去除边缘效应

        # 4. 自适应阈值计算
        abs_conv = np.abs(conv_vertical)
        mean_val = np.mean(abs_conv)
        std_val = np.std(abs_conv)
        threshold = mean_val + 2 * std_val

        # 5. 二值化边缘图
        binary_edges = (np.abs(conv_vertical) > threshold).astype(np.uint8) * 255

        # 6. 周期性分析
        mid_slice = slice(conv_vertical.shape[0] // 3, 2 * conv_vertical.shape[0] // 3)
        horizontal_proj = conv_vertical[mid_slice, :].mean(axis=0)

        fft_values = np.abs(fft(horizontal_proj))
        freqs = fftfreq(len(horizontal_proj))
        dominant_freq = freqs[np.argmax(fft_values[1:len(freqs) // 2]) + 1]
        period_pixels = int(1 / dominant_freq) if dominant_freq != 0 else 0

        # 7. 创建4幅分析图
        def create_plots():
            plt.figure(figsize=(8, 6))

            # 原始图像与矫正图像
            plt.subplot(4, 2, 1)
            plt.imshow(img)
            plt.title("Original Image")

            plt.subplot(4, 2, 2)
            plt.imshow(red_channel, cmap='gray')
            plt.title("Enhanced Red Channel")

            # 卷积结果热力图
            plt.subplot(4, 2, 3)
            plt.imshow(conv_vertical, cmap='jet', aspect='auto')
            plt.colorbar(label='Edge Response')
            plt.title("Vertical Edge Detection Heatmap")

            # 二值化边缘图
            plt.subplot(4, 2, 4)
            plt.imshow(binary_edges, cmap='gray')
            plt.title(f"Binary Edge Map (Threshold: {threshold:.2f})")

            # 水平投影与周期检测
            plt.subplot(4, 2, 5)
            plt.plot(horizontal_proj, 'r-', label='Edge Response')
            if period_pixels > 0:
                plt.axvline(x=period_pixels, color='b', linestyle='--',
                            label=f'Detected Period: {period_pixels} pixels')
            plt.title("Horizontal Projection with Period Detection")
            plt.xlabel("X Position (pixels)")
            plt.ylabel("Response Intensity")
            plt.grid(True)
            plt.legend()

            # 3D响应可视化
            ax = plt.subplot(4, 2, 6, projection='3d')
            x = np.arange(conv_vertical.shape[1])
            y = np.arange(conv_vertical.shape[0])
            X, Y = np.meshgrid(x, y)
            ax.plot_surface(X, Y, conv_vertical, cmap='viridis', rstride=10, cstride=10)
            ax.set_xlabel('X Position')
            ax.set_ylabel('Y Position')
            ax.set_zlabel('Response Intensity')
            plt.title("3D Edge Response")

            # 卷积计算之后进行二值化处理得到的波形图
            thresh_binary = [50 if x > (max(horizontal_proj) - min(horizontal_proj)) // 2 else 0 for x in
                             horizontal_proj]
            plt.subplot(4, 2, 7)
            plt.plot(thresh_binary, 'blue')
            plt.title('Binary_edge')
            plt.xlabel("X Position (pixels)")
            plt.ylabel("Dichotomous Value")
            plt.grid(True)

            # 频谱分析
            plt.subplot(4, 2, 8)
            plt.plot(freqs[:len(freqs) // 2], fft_values[:len(freqs) // 2])
            plt.title("Frequency Spectrum")
            plt.xlabel("Frequency")
            plt.ylabel("Magnitude")
            plt.grid(True)

            plt.tight_layout()

        # 将绘图任务添加到队列
        plot_thread.add_plot_task(create_plots, period_pixels, threshold)

        return {
            'period': period_pixels,
            'threshold': threshold,
            'projection': horizontal_proj,
            'fft': fft_values,
            'freqs': freqs
        }

# ==================== 事件处理器 ====================
class MouseHandler:
    def __init__(self):
        self.state = MouseState()
        self.tools = {
            DrawingTool.RECTANGLE: RectangleDrawer(),
            DrawingTool.CIRCLE: CircleDrawer(),
            DrawingTool.LINE: LineDrawer()
        }
        self.current_tool = DrawingTool.RECTANGLE

    def handle_event(self, event, x, y, flags, param):
        self.state.current_pos = (x, y)

        if event == cv2.EVENT_LBUTTONDOWN:
            self.state.left_down = True
            self.state.start_pos = (x, y)
            self.state.distance = 0.0

        elif event == cv2.EVENT_LBUTTONUP:
            self.state.left_down = False
            if self.state.start_pos != (-1, -1):
                print(f"[{self.state.start_pos}-->{self.state.current_pos}]",
                      f"移动距离: {self.state.distance:.2f} Px")

        elif event == cv2.EVENT_RBUTTONDOWN:
            self._cycle_tool()

    def _cycle_tool(self):
        tools = list(DrawingTool)
        current_idx = tools.index(self.current_tool)
        self.current_tool = tools[(current_idx + 1) % len(tools)]
        print(f"切换到绘图工具: {self.current_tool.name}")

    def apply_drawing(self, frame):
        return self.tools[self.current_tool].draw(frame, self.state)

class KeyboardHandler:
    def __init__(self, plot_thread: PlotThread):
        self.commands = {
            ord('q'): self._exit,
            ord('s'): self._save_frame,
            ord('c'): self._cycle_colormode,
            ord('i'): self._capture_frame,
            ord('o'): self._analyze_stripes,
            ord('r'): self._reset_drawings
        }
        self.colormode = ColorMode.BGR
        self.frame_to_save = None
        self.capture_windows: List[CaptureWindow] = []
        self.plot_thread = plot_thread
        self.analyzer = StripeAnalyzer()

    def handle_events(self, frame):
        self.frame_to_save = frame
        key = cv2.waitKey(1) & 0xFF
        if key in self.commands:
            self.commands[key](frame)

    def _exit(self, _=None):
        print("退出程序")
        # 停止所有截图窗口线程
        for window in self.capture_windows:
            window.running = False
        # 停止绘图线程
        self.plot_thread.stop()
        cv2.destroyAllWindows()
        raise SystemExit

    def _save_frame(self, _=None):
        if self.frame_to_save is not None:
            cv2.imwrite(f"frame_{self.colormode.name}.jpg", self.frame_to_save)
            print(f"已保存为 frame_{self.colormode.name}.jpg")

    def _cycle_colormode(self, _=None):
        modes = list(ColorMode)
        current_idx = modes.index(self.colormode)
        self.colormode = modes[(current_idx + 1) % len(modes)]
        print(f"颜色模式切换至: {self.colormode.name}")

    def _capture_frame(self, frame):
        """捕获当前帧并在新线程中显示"""
        # 根据当前颜色模式处理帧
        if self.colormode == ColorMode.GRAY:
            captured = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            if len(captured.shape) == 2:
                captured = cv2.cvtColor(captured, cv2.COLOR_GRAY2BGR)
        elif self.colormode == ColorMode.HSV:
            captured = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        else:
            captured = frame.copy()

        # 创建唯一窗口名
        window_name = f"Capture {len(self.capture_windows) + 1} ({self.colormode.name})"

        # 创建并启动截图窗口线程
        capture_window = CaptureWindow(window_name, captured)
        self.capture_windows.append(capture_window)
        capture_window.start()

        print(f"已截图并显示在窗口 {window_name}")

    def _analyze_stripes(self, frame):
        """分析条纹模式"""
        if self.frame_to_save is not None:
            print("开始条纹分析...")
            results = self.analyzer.analyze(self.frame_to_save, self.plot_thread)
            print(f"检测到的条纹周期: {results['period']} 像素")
            print(f"自适应阈值: {results['threshold']:.2f}")

    def _reset_drawings(self, _=None):
        """重置所有绘图状态"""
        global reset
        reset = True
        print("已复位！")
        self.frame_to_save = None

    def convert_colormode(self, frame):
        if self.colormode == ColorMode.BGR:
            return frame
        elif self.colormode == ColorMode.GRAY:
            return cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        elif self.colormode == ColorMode.HSV:
            return cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)

# ==================== 主框架 ====================
class VideoProcessor:
    def __init__(self, source=0):
        self.cap = cv2.VideoCapture(source)
        if not self.cap.isOpened():
            raise RuntimeError("无法打开视频源")

        # 设置合理的默认分辨率
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1024)  # 1920 | 1600 | 1280 | 1280 | 1024 | 640
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT,768)  # 1080 | 1200 | 960  | 720  | 768  | 480

        # 初始化绘图线程
        self.plot_thread = PlotThread()
        self.plot_thread.start()

        # 初始化事件处理器
        self.mouse = MouseHandler()
        self.keyboard = KeyboardHandler(self.plot_thread)

        #建立窗口名称并绑定事件
        self.setup_window()

        # 初始化帧
        self.last_period = 0
        self.kernel_left = None
        self.kernel_right = None
        self.kernel_up = None
        self.kernel_down = None
        self.row_first_point = 0
        self.column_first_point = 0
        self.T = 0
        self.row_point = 0
        self.column_point = 0

    def setup_window(self):
        cv2.namedWindow("Video Frame", cv2.WINDOW_NORMAL)
        cv2.setMouseCallback("Video Frame", self.mouse.handle_event)


    def row_fft_freq(self,frame):
        global reset
        #============自动计算条纹周期（先进行卷积计算再进行傅里叶变化）================
        red_channel = frame[:, :, 2]
        red_channel = cv2.normalize(red_channel, None, 0, 255, cv2.NORM_MINMAX)

        kernel_height, kernel_width = 3, 3
        vertical_kernel = np.zeros((kernel_height, kernel_width))
        vertical_kernel[:, 1] = 3
        vertical_kernel[:, [0, 2]] = -1

        conv_vertical = signal.convolve2d(red_channel, vertical_kernel, mode='same', boundary='symm')
        conv_vertical = conv_vertical[:, 10:-10]  # 去除边缘效应

        mid_slice = slice(conv_vertical.shape[0] // 5, 4 * conv_vertical.shape[0] // 5)
        horizontal_proj = conv_vertical[mid_slice, :].mean(axis=0)


        fft_values = np.abs(fft(horizontal_proj))
        freqs = fftfreq(len(horizontal_proj))
        dominant_freq = freqs[np.argmax(fft_values[1:len(freqs) // 2]) + 1]
        period_pixels = int(1 / dominant_freq) if dominant_freq != 0 else 0


        # ==========自动策略以寻找中间最大值并跟随条纹dx位移=========
        flat_horizontal_proj = horizontal_proj.flatten()
        left_right = period_pixels // 2  # 计算周期的一半,根据香农采样定理。

        if reset:
            width = int(frame.shape[1]) # 640|1920
            mid_width = width//2  #计算相机的中间

            left = mid_width - left_right
            right = mid_width + left_right
            argmax  = np.argmax(flat_horizontal_proj[left:right]) #找到最大值的像素的索引

            MAX = left + argmax
            self.row_first_point = MAX + 10   # 10是由于卷积计算之后得到的数组去除了边缘左右十个像素格
            self.kernel_left = MAX - left_right
            self.kernel_right = MAX + left_right
        else:
            argmax = np.argmax(flat_horizontal_proj[self.kernel_left:self.kernel_right])
            MAX = self.kernel_left + argmax
            self.kernel_left = MAX - left_right
            self.kernel_right = MAX + left_right
        return period_pixels,MAX+10

    def column_fft_freq(self,frame):
        global reset
        red_channel = frame[:, :, 2]
        red_channel = cv2.normalize(red_channel, None, 0, 255, cv2.NORM_MINMAX)

        kernel_height, kernel_width = 3, 3
        vertical_kernel = np.zeros((kernel_height, kernel_width))
        vertical_kernel[1,:] = 3
        vertical_kernel[[0,2],:] = -1

        conv_vertical = signal.convolve2d(red_channel, vertical_kernel, mode='same', boundary='symm')
        conv_vertical = conv_vertical[10:-10, :]  # 去除边缘效应

        mid_slice = slice(conv_vertical.shape[1] // 5, 4 * conv_vertical.shape[1] // 5)
        horizontal_proj = conv_vertical[:,mid_slice].mean(axis=1)

        # ==========自动策略以寻找中间最大值并跟随条纹dy位移=========
        flat_horizontal_proj = horizontal_proj.flatten()
        up_down =  3  # 3是目前最好的跟踪策略 [IMPORTANT]
        if reset:
            height = int(frame.shape[0])  # 480|1080
            mid_height = height // 2  # 计算相机的中间位置

            up = mid_height - up_down
            down = mid_height + up_down
            argmax = np.argmax(flat_horizontal_proj[up:down])  # 找到最大值的像素的索引
            MAX = up + argmax
            self.column_first_point = MAX + 10  # 10是由于卷积计算之后得到的数组去除了边缘上下十个像素格
            self.kernel_up = MAX - up_down
            self.kernel_down = MAX + up_down
            reset = False
        else:
            argmax = np.argmax(flat_horizontal_proj[self.kernel_up:self.kernel_down])
            MAX = self.kernel_up + argmax
            self.kernel_up = MAX - up_down
            self.kernel_down = MAX + up_down
        return MAX + 10

    def run(self):
        try:
            while True:
                ret, frame = self.cap.read()
                frame = cv2.flip(frame,1)
                if not ret:
                    break
                if not reset:
                    #frame[:,self.row_point-2:self.row_point+3,2] += np.array([1,2,3,2,1],dtype=np.uint8)
                    frame[self.column_point,:] += 1 #1是目前最好的跟踪策略！[IMPORTANT]
                    frame[:,self.row_point] += 2


                # frame = cv2.resize(frame,None,fx=2,fy=1) # ===相机伸缩比例
                self.T,self.row_point = self.row_fft_freq(frame)  # ===计算列向莫尔条纹的位移以及莫尔条纹的周期
                self.column_point = self.column_fft_freq(frame) # ===计算行向位移

        # ============= 处理键盘事件 =============
                self.keyboard.handle_events(frame)

                # 转换颜色空间
                processed = self.keyboard.convert_colormode(frame)

                # 灰度图转回BGR显示
                if len(processed.shape) == 2:
                    processed = cv2.cvtColor(processed, cv2.COLOR_GRAY2BGR)

                # 处理鼠标绘图
                processed = self.mouse.apply_drawing(processed)

                # 显示当前状态和条纹周期
                self._display_status(processed)

        # ============= 图像像素线性拉伸0-255增强对比度 ===========
                processed = cv2.normalize(processed,None,0,255,cv2.NORM_MINMAX)
                cv2.imshow("Video Frame", processed)

        except SystemExit:
            pass
        finally:
            self.release_resources()

    def _display_status(self, frame):
        """改进的状态显示"""
        status_lines = [
            f"Mode: {self.keyboard.colormode.name}",
            f"Tool: {self.mouse.current_tool.name}",
            f"Resolution: {frame.shape[1]}x{frame.shape[0]}"
        ]

        result = np.sqrt((self.row_point - self.row_first_point) ** 2 + (
                    self.column_point - self.column_first_point) ** 2) / self.T * 0.16
        freq_info = f"Cycle:{self.T}px | dx:{self.row_point - self.row_first_point}px | dy:{self.column_point - self.column_first_point}px | Move:{result:.4f}"
        cv2.putText(frame, freq_info,
                    (frame.shape[1] // 6, frame.shape[0] - 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.1, (255, 128, 0), 2)

        cv2.line(frame, (self.row_point, 1), (self.row_point, frame.shape[0] - 1), (200, 150, 100), 1)
        cv2.line(frame, (1, self.column_point), (frame.shape[1] - 1, self.column_point), (200, 150, 10), 1)
        cv2.circle(frame, (self.row_point, self.column_point), 3, (200, 255, 50), -1)

        for i, line in enumerate(status_lines):
            cv2.putText(frame, line, (10, 30 + i * 30),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)

    def release_resources(self):
        """显式释放所有资源"""
        if hasattr(self, 'cap') and self.cap.isOpened():
            self.cap.release()
        if hasattr(self, 'plot_thread'):
            self.plot_thread.stop()
        cv2.destroyAllWindows()
        print("所有资源已释放")
        exit()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.release_resources()

if __name__ == "__main__":
    num = int(input('请输入摄像头编号>:'))
    with VideoProcessor(num) as processor:
        processor.run()