**LSTM（Long Short-Term Memory，长短期记忆网络）** 是一种改进的循环神经网络（RNN），由 Hochreiter 和 Schmidhuber 于 1997 年提出，主要用于处理序列数据，并缓解普通 RNN 的梯度消失/爆炸问题。

## 核心思想
LSTM 通过**细胞状态（Cell State）和**门控机制**控制信息流动：
- **遗忘门**：决定丢弃哪些旧信息
- **输入门**：决定写入哪些新信息
- **输出门**：决定输出哪些信息

## 基本公式
设当前输入为 $x_t$，上一时刻隐藏状态为 $h_{t-1}$，细胞状态为 $C_{t-1}$：

$f_t = \sigma(W_f[h_{t-1},x_t]+b_f)$

$i_t = \sigma(W_i[h_{t-1},x_t]+b_i)$

$\tilde{C}_t = \tanh(W_C[h_{t-1},x_t]+b_C)$

$C_t = f_t \odot C_{t-1} + i_t \odot \tilde{C}_t$

$o_t = \sigma(W_o[h_{t-1},x_t]+b_o)$

$h_t = o_t \odot \tanh(C_t)$

其中 $\sigma$ 是 Sigmoid 函数，$\odot$ 表示逐元素相乘。

## 优点
- 能捕捉较长距离的依赖关系
- 比普通 RNN 更稳定
- 在文本、语音、时间序列等任务中表现良好

## 缺点
- 参数多、计算量较大
- 训练较慢
- 序列计算难以并行，相比 Transformer 效率较低

## 常见变体
- **GRU**：更简化，只有更新门和重置门
- **双向 LSTM（BiLSTM）**：同时利用过去和未来信息
- **多层 LSTM / 堆叠 LSTM**：增强表示能力

LSTM 常用于机器翻译、文本分类、语音识别、时间序列预测等任务。如今很多场景已被 Transformer 取代，但 LSTM 仍是理解序列建模的重要基础模型。