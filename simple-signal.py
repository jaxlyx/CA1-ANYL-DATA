import numpy as np
import cv2
import matplotlib.pyplot as plt
from skimage.measure import label, regionprops

# === Step 1: 加载灰度视频（假设已模糊）===
video_path ="C:\\Users\\Administrator\\Desktop\\datareport\\pre-neuro-mp4\\ms_m217_20180508-lowbit-processed.avi"
cap = cv2.VideoCapture(video_path)
frames = []

print("Loading video (already blurred & grayscale)...")
while True:
    ret, frame = cap.read()
    if not ret:
        break
    if frame.ndim == 3:
        frame = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)

    frames.append(frame.astype(np.float32))

cap.release()
video = np.stack(frames, axis=0)  # shape: (T, H, W)
print(f"Video shape: {video.shape}")

# === Step 2: 平均图像（投影）===
avg_img = np.mean(video, axis=0)

# === Step 3: Otsu 二值化 ===
norm_img = (avg_img - avg_img.min()) / (avg_img.max() - avg_img.min())
otsu_thresh = cv2.threshold((norm_img * 255).astype(np.uint8), 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1]

# === Step 4: 连通域分析提取 ROI ===
label_img = label(otsu_thresh)
regions = regionprops(label_img)

print(f"Found {len(regions)} candidate ROIs")

# === Step 5: 过滤小区域并提取 ROI mask ===
min_area = 30
roi_masks = []
roi_coords = []

for region in regions:
    if region.area >= min_area:
        roi_mask = (label_img == region.label)
        roi_masks.append(roi_mask)
        roi_coords.append(region.centroid)

# === Step 6: 可视化中心点 ===
plt.imshow(avg_img, cmap='gray')
for y, x in roi_coords:
    plt.plot(x, y, 'ro', markersize=3)
plt.title("Detected Neurons (Centroids)")
plt.show()

# === Step 7: 提取时间序列 ===
signals = np.zeros((len(roi_masks), video.shape[0]))

for i, mask in enumerate(roi_masks):
    for t in range(video.shape[0]):
        signals[i, t] = video[t][mask].mean()

np.save("C:\\Users\\Administrator\\Desktop\\datareport\\pre-neuro-mp4\\0508fast_roi_signals.npy", signals)
print(f"Signals shape: {signals.shape}, saved to 0508fast_roi_signals.npy")
