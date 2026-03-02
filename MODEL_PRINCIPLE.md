# RadarCube 3D Gaussian Compression 原理说明

本文档说明本项目如何对 RadarCube (`R=500, D=128, A=240`) 进行 3D 高斯建模、渲染重建与参数压缩。

## 1. 项目目标

给定单帧或多帧雷达立方体 `X(r,d,a)`（range, doppler, azimuth），用少量可学习高斯参数替代稠密体素，达到：

- 保留主要结构与能量分布（高保真重建）
- 显著降低存储大小（高压缩比）
- 可解码恢复并评估质量（闭环可验证）

## 2. 与 RadarSplat 的关系

该实现参考 RadarSplat 的核心思想：用可学习高斯参数表达雷达信号，并在训练后对参数进行量化压缩。  
参考仓库：[umautobots/radarsplat](https://github.com/umautobots/radarsplat)

本项目为工程化轻量版本，重点在 RadarCube 压缩重建闭环：

- 优先采用轴对齐尺度（稳定训练）
- 默认使用多投影监督（`multi-proj`）降低显存压力
- 先保证稳定可用，再扩展更复杂物理建模

## 3. 数据预处理与监督目标

输入 `radarCube` 经过：

1. `nan/inf` 清理
2. 非负截断
3. `log1p` 压缩动态范围
4. 分位数裁剪（默认 `0.5% ~ 99.5%`）
5. 归一化到 `[0,1]`

随后构造三种投影监督：

- `RA = sum_D X`，形状 `[R, A]`
- `RD = sum_A X`，形状 `[R, D]`
- `DA = sum_R X`，形状 `[D, A]`

每个投影再做 `0~1` 归一化，用于稳定损失优化。

## 4. 3D 高斯参数化

每个高斯 `i` 使用参数：

- `mu_i = (mu_r, mu_d, mu_a)`：中心位置
- `sigma_i = (sigma_r, sigma_d, sigma_a)`：三轴尺度
- `amp_i`：振幅（强度）
- `noise_prob_i`：噪声概率（用于降低无效贡献）
- `quat_i`：旋转四元数（MVP 中主要保留接口）

有效权重定义为：

`w_i = amp_i * (1 - noise_prob_i)`

## 5. 渲染/重建原理

### 5.1 一维核分解（可分离高斯）

对每个轴先计算 1D 高斯核：

`g_r(i,r) = exp(-0.5 * ((r - mu_r_i)/sigma_r_i)^2)`  
`g_d(i,d) = exp(-0.5 * ((d - mu_d_i)/sigma_d_i)^2)`  
`g_a(i,a) = exp(-0.5 * ((a - mu_a_i)/sigma_a_i)^2)`

这样 3D 高斯贡献可写为三轴乘积，计算效率高。

### 5.2 投影渲染（默认）

使用分块（chunk）累加所有高斯贡献，避免显存爆炸：

- `RA(r,a) = Σ_i w_i * g_r(i,r) * g_a(i,a) * Σ_d g_d(i,d)`
- `RD(r,d) = Σ_i w_i * g_r(i,r) * g_d(i,d) * Σ_a g_a(i,a)`
- `DA(d,a) = Σ_i w_i * g_d(i,d) * g_a(i,a) * Σ_r g_r(i,r)`

最终将渲染结果归一化到 `[0,1]`。

### 5.3 体渲染（可选）

在 `cube-direct` 模式下可直接重建：

`X_hat(r,d,a) = Σ_i w_i * g_r(i,r) * g_d(i,d) * g_a(i,a)`

该模式更重但可直接约束体素误差。

## 6. 训练优化

默认训练模式 `multi-proj` 的损失为：

- 三投影 L1 重建损失（RA/RD/DA 加权）
- 稀疏正则（抑制无意义高振幅）
- 尺度正则（防止高斯过度膨胀）

可写为：

`L = λ_ra * |RA_hat - RA|_1 + λ_rd * |RD_hat - RD|_1 + λ_da * |DA_hat - DA|_1 + λ_sp * mean(amp) + λ_sc * mean(scale)`

若启用 `cube-direct`，再加体素 L1 项。

## 7. 参数压缩（codec）

训练完成后导出高斯参数为 `model_params.npz`，再进行量化压缩：

- `means`：默认 16 bit
- `scales`：默认 12 bit
- `amps`：默认 8 bit
- `noise_probs`：默认 8 bit
- `quats`：默认 10 bit

每个参数保存为压缩 `npz`，并在 `meta.json` 中记录：

- 量化 bit 数
- 原始 shape
- 反量化所需 min/max

解码后生成 `decoded_model_params.npz`，用于压缩后质量评估。

## 8. 输出结果如何解读

关键结果文件：

- `metrics_pre_compress.json`：压缩前质量
- `metrics_post_compress.json`：压缩后质量
- `compression_report.json`：压缩体积与压缩比
- `projections_final.png`：三投影 target/pred 对比图

常见判断标准：

- `PSNR` 越高越好
- `SSIM_like` 越接近 1 越好
- `pre -> post` 变化越小，说明压缩引入误差越小

## 9. 当前实现边界与后续方向

当前 MVP 特点：

- 轴对齐尺度为主，旋转参数暂未深度参与渲染
- 主要依赖三投影监督
- 适合快速验证“重建-压缩”闭环

可扩展方向：

- 引入旋转协方差渲染（充分使用四元数）
- 融合更强雷达物理先验（多路径、泄漏、占据等）
- 批量序列训练与率失真自动调参
