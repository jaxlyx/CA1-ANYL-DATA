import numpy as np
from oasis.functions import deconvolve
import os

# ====== 文件路径 ======
npz_path = r"F:\往期课程\高等计算神经期末大作业\0402cnmfe_signals.npz"
output_path = r"F:\往期课程\高等计算神经期末大作业\0402_deconvolved_S.npy"

# ====== 加载数据 ======
data = np.load(npz_path)
C = data['C']  # 原始钙信号，shape: (n_neurons, n_frames)

# ====== 对每个神经元进行反卷积 ======
S_deconv = []  # 存储反卷积结果

for i in range(C.shape[0]):
    c_trace = C[i]
    c_trace = np.nan_to_num(c_trace)  # 处理NaN
    s, _, _ = deconvolve(c_trace, penalty=1)  # OASIS反卷积
    S_deconv.append(s)

S_deconv = np.array(S_deconv)  # shape: (n_neurons, n_frames)

# ====== 保存为 .npy 文件 ======
np.save(output_path, S_deconv)
print(f"反卷积完成，结果已保存到：{output_path}")