import av
import numpy as np
import matplotlib.pyplot as plt
import os
from tqdm import tqdm
import cv2

# 输入和输出路径
input_path = 'F:/浏览器下载/ms_m217_20180508_17265330.avi'
output_path = 'C:/Users/Administrator/Desktop/datareport/pre-neuro-mp4/ms_m217_20180508-lowbit-processed.avi'

# 设置处理参数
frame_count = 0
frame_interval = 2  # 每2帧取一帧
input_container = av.open(input_path)
video_stream = input_container.streams.video[0]


# 初始化输出容器和流
output_container = av.open(output_path, mode='w')
output_stream = output_container.add_stream('mpeg4', rate=video_stream.average_rate // frame_interval)
output_stream.bit_rate = 1_000_000  # 设置高比特率以避免压缩导致模糊

# 时间基和起始帧 PTS
time_base = video_stream.time_base
start_pts = round(1.5 / time_base)  # 跳过前1.5秒

# 获取总帧数
total_frames = video_stream.frames
if total_frames == 0:
    total_frames = int(input_container.duration * video_stream.average_rate * 1e-6)  # 若未知则估算

print(total_frames)
# 解码视频并处理
for frame in tqdm(input_container.decode(video=0), total=total_frames, desc="Processing frames"):
    if frame.pts is None or frame.pts < start_pts:
        continue
    if frame_count % frame_interval == 0:
        # 转灰度图
        gray = frame.to_ndarray(format='gray')

        # 使用 OpenCV 高斯模糊
        blurred = cv2.GaussianBlur(gray, (3, 3), sigmaX=0.3)
        blurred = np.clip(blurred, 0, 255).astype(np.uint8)

        # 写入输出视频
        video_frame = av.VideoFrame.from_ndarray(blurred, format='gray')
        for packet in output_stream.encode(video_frame):
            output_container.mux(packet)

    frame_count += 1

# 写入剩余帧
for packet in output_stream.encode(None):
    output_container.mux(packet)

# 关闭容器
input_container.close()
output_container.close()

print("处理完成，总帧数：", frame_count)
