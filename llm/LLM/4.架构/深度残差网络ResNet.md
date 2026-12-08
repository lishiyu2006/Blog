# 深度残差网络ResNet

**深度残差网络（Deep Residual Network, ResNet）** 是一类通过堆叠**残差块**构建的深度神经网络。其核心定义特征是：每个残差块不直接学习目标映射 $H(x)$，而是学习输入与输出之间的**残差映射** $F(x)=H(x)−x$，并通过捷径连接（shortcut connection）将输入 xx 恒等映射后与残差输出相加

## 核心思想

深度残差网络的核心思想是：**不让堆叠层直接学习目标映射 $H(x)$，而是学习残差映射 $F(x)=H(x)-x$，再通过捷径连接把输入 $x$ 加回去**。这样，若某些层是冗余的，网络只需把残差 $F(x)$ 学成 0，就等价于恒等映射，深层网络至少不会比浅层网络更差。

一句话：**用“残差学习 + 捷径连接”把“拟合恒等映射”这件难事，变成“把残差学成 0”这件容易事。**

---

## 基本公式

### 1. 残差块定义

设输入为 $x$，期望学习的目标映射为 $H(x)$。残差块学习：

$F(x)=H(x)-x$

因此输出为：

$H(x)=F(x)+x$

其中：

- $F(x)$：残差函数，由若干卷积层学习；
- $x$：通过捷径连接直接传过来的恒等映射；
- $F(x)+x$：逐元素相加。

若用两层卷积表示残差路径，可写为：

$F(x)=W_2\,\sigma(W_1x)$

忽略 BN 和偏置时：

$y=F(x)+x=W_2\sigma(W_1x)+x$

---

### 2. 维度不匹配时的公式

当 $F(x)$ 与 $x$ 的通道数或空间尺寸不一致时，捷径连接需做线性投影：

$y=F(x)+W_sx$

其中 $W_s$ 通常是 $1\times1$ 卷积，用于匹配维度。若维度一致，则 $W_s=I$，即：

$y=F(x)+x$

---

### 3. 多层残差展开公式

把第 $l$ 个残差块写成：

$x_{l+1}=x_l+F(x_l,W_l)$

递推到第 $L$ 层：

$x_L=x_l+\sum_{i=l}^{L-1}F(x_i,W_i)$

这说明：**深层特征 $x_L$ 可以看作浅层特征 $x_l$ 加上一系列残差**。信息可以通过捷径连接跨层传递。

---

### 4. 反向传播梯度公式

损失 $\mathcal{L}$ 对浅层 $x_l$ 的梯度为：

$\frac{\partial \mathcal{L}}{\partial x_l}=\frac{\partial \mathcal{L}}{\partial x_L}\left(1+\frac{\partial}{\partial x_l}\sum_{i=l}^{L-1}F(x_i,W_i)\right)$

展开为：

$\frac{\partial \mathcal{L}}{\partial x_l}=\frac{\partial \mathcal{L}}{\partial x_L}+\frac{\partial \mathcal{L}}{\partial x_L}\sum_{i=l}^{L-1}\frac{\partial F(x_i,W_i)}{\partial x_l}$

其中第一项 $\frac{\partial \mathcal{L}}{\partial x_L}$ 是**直接梯度通路**，不经过中间层连乘。因此即使残差路径的梯度很小，梯度仍可通过捷径连接回传，缓解梯度消失。

---

## 为什么能解决退化问题

退化问题指：网络加深后，训练误差反而变大，而不是过拟合。残差块提供两种性质：

1. **恒等映射保底**：若某层最优映射接近恒等映射，只需令 $F(x)\to 0$，输出为 $x$。这比让多个非线性层从头拟合恒等映射容易。
2. **梯度高速公路**：反向传播时梯度可通过 $x_{l+1}=x_l+F(x_l)$ 中的 $x_l$ 直接回流，减少连乘导致的梯度消失。

因此，残差网络使训练极深网络成为可能。

---

## 两种常见残差块公式

### 基础块 Basic Block

用于 ResNet-18/34：

$y=\mathcal{F}(x,\{W_i\})+x$

其中 $\mathcal{F}$ 通常为：

$\text{Conv}_{3\times3}\rightarrow\text{BN}\rightarrow\text{ReLU}\rightarrow\text{Conv}_{3\times3}\rightarrow\text{BN}$

最后与 $x$ 相加后再 ReLU。

### 瓶颈块 Bottleneck Block

用于 ResNet-50/101/152：

$\mathcal{F}(x)=W_3\,\sigma(W_2\,\sigma(W_1x))$

其中：

- $W_1$：$1\times1$ 卷积降维；
- $W_2$：$3\times3$ 卷积提取特征；
- $W_3$：$1\times1$ 卷积升维；
- 最后与捷径连接相加。

公式仍为：

$y=\mathcal{F}(x)+x$

---

## 最简总结

| 项目     | 内容                                   |
| ------ | ------------------------------------ |
| 核心思想   | 学习残差 $F(x)=H(x)-x$，而非直接学习 $H(x)$     |
| 基本公式   | $y=F(x)+x$                           |
| 维度匹配   | $y=F(x)+W_sx$                        |
| 多层展开   | $x_L=x_l+\sum_{i=l}^{L-1}F(x_i,W_i)$ |
| 梯度优势   | 梯度含直接项，缓解梯度消失                        |
| 退化问题解法 | 冗余层令 $F(x)\to0$，实现恒等映射保底             |
| 代表结构   | Basic Block、Bottleneck Block         |