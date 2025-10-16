import cv2
import numpy as np
import matplotlib.pyplot as plt
import pandas as pd
import os
from scipy.ndimage import gaussian_filter1d

video_path = 'F:\\浏览器下载\\behav_m217_20180407_15550755.mp4'
cap = cv2.VideoCapture(video_path)

# 获取视频信息
fps = cap.get(cv2.CAP_PROP_FPS)
positions = []

# 设置裁剪区域（你手动确认好的）
x1, y1, x2, y2 = 105, 185, 575, 212  # 注意 y2 必须大于 y1

# 输出视频配置
output_video_path = 'C:\\Users\\Administrator\\Desktop\\datareport\\0407confirmed_track_output.avi'
fourcc = cv2.VideoWriter_fourcc(*'XVID')
frame_width = x2 - x1
frame_height = y2 - y1
out = cv2.VideoWriter(output_video_path, fourcc, fps, (frame_width, frame_height))

while True:
    ret, frame = cap.read()
    if not ret:
        break

    # 裁剪帧
    cropped = frame[y1:y2, x1:x2]

    # 灰度处理+二值化
    gray = cv2.cvtColor(cropped, cv2.COLOR_BGR2GRAY)
    _, binary = cv2.threshold(gray, 50, 255, cv2.THRESH_BINARY_INV)

    # 查找轮廓
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if contours:
        largest = max(contours, key=cv2.contourArea)
        if cv2.contourArea(largest) > 100:  # 排除小噪声
            M = cv2.moments(largest)
            if M["m00"] > 0:
                cx = int(M["m10"] / M["m00"])
                cy = int(M["m01"] / M["m00"])
                positions.append(cx + x1)

                # 在裁剪帧上画出圆点（注意是相对裁剪区域）
                cv2.circle(cropped, (cx, cy), 5, (0, 0, 255), -1)

    # 写入视频
    out.write(cropped)

cap.release()
out.release()
cv2.destroyAllWindows()

# 时间轴 & 归一化位置
positions = np.array(positions)
time = np.arange(len(positions)) / fps

# 转为 numpy
positions = np.array(positions)
time = np.arange(len(positions)) / fps

# --- 去除异常跳跃 ---
diffs = np.abs(np.diff(positions, prepend=positions[0]))
jump_threshold = 100  # 根据你的视频缩放和fps，这个值可调
positions_cleaned = positions.astype(float)
positions_cleaned[diffs > jump_threshold] = np.nan

# --- 插值填补 NaN ---
# 找出哪些点是 NaN
nan_mask = np.isnan(positions_cleaned)
not_nan_idx = np.where(~nan_mask)[0]
nan_idx = np.where(nan_mask)[0]

# 线性插值
positions_interp = positions_cleaned.copy()
positions_interp[nan_mask] = np.interp(nan_idx, not_nan_idx, positions_cleaned[~nan_mask])

# --- 高斯平滑 ---
positions_smooth = gaussian_filter1d(positions_interp, sigma=2)

# --- 归一化位置 ---
normalized_positions = (positions_smooth - x1) / (x2 - x1)

# 可视化轨迹
plt.plot(time / 60, normalized_positions, color='blue')
plt.xlabel("Time (min)")
plt.ylabel("Normalized Position (0–1)")
plt.title("Smoothed Mouse Position on Linear Track")
plt.tight_layout()
plt.show()

# 保存修正后轨迹
df = pd.DataFrame({
    'Time_s': time,
    'Position_px': positions_smooth,
    'Normalized Position': normalized_positions
})
output_csv = 'C:\\Users\\Administrator\\Desktop\\datareport\\0407trackpos.csv'
df.to_csv(output_csv, index=False)
print(f"✅ 已保存平滑后的位置轨迹表格到 {output_csv}")



