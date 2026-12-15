# Seq2Seq Attention 的 PyTorch 版笔记

本目录中的 `seq2seq_attention_pytorch.py` 是 `seq2seq_attention_tf2.2.ipynb` 的 PyTorch 改写版。原 notebook 用 TensorFlow/Keras 实现「西班牙语 -> 英语」翻译；这里默认也保持这个方向，若想改成「英语 -> 西班牙语」，运行时加 `--english-to-spanish`。

## 运行方式

在容器中运行：

```bash
docker compose exec dl-lab python seq2seq_attention_pytorch.py --shape-demo
docker compose exec dl-lab python seq2seq_attention_pytorch.py --num-examples 512 --epochs 1 --batch-size 32 --hidden-size 128 --embedding-dim 64
```

更接近原 notebook 的训练配置：

```bash
docker compose exec dl-lab python seq2seq_attention_pytorch.py --num-examples 30000 --epochs 10
```

训练结束会保存：

- `seq2seq_attention_pytorch.pt`：模型权重和词表。
- `attention.png`：一次翻译的 attention 权重热力图。

## 数据流

数据来自 `data_spa_en/spa.txt`，每行形如：

```text
Go.    Ve.
```

脚本会做这些预处理：

1. 小写化。
2. 去除西班牙语重音，如 `frío -> frio`。
3. 在标点前后补空格。
4. 加上 `<start>` 和 `<end>`。
5. 建立词表，把 token 转成整数 id。
6. 用 padding 把同一个 batch 中的句子补到一样长。

因此一个 batch 的输入形状是：

```text
source: (B, T_in)
target: (B, T_out)
```

其中：

- `B` 是 batch size。
- `T_in` 是这个 batch 中输入句子的最大长度。
- `T_out` 是这个 batch 中目标句子的最大长度。
- 每个位置存的是一个词 id，不是 one-hot 向量。

## 模型结构

```mermaid
flowchart LR
    S["source ids<br/>B x T_in"] --> SE["source embedding<br/>B x T_in x E"]
    SE --> ENC["Encoder GRU"]
    ENC --> EO["encoder_outputs / EO<br/>B x T_in x H"]
    ENC --> EH["encoder hidden<br/>1 x B x H"]
    EH --> DEC["Decoder GRU step"]
    EO --> ATT["Bahdanau Attention"]
    DEC --> ATT
    ATT --> C["context_vector<br/>B x H"]
    X["target previous token<br/>B x 1"] --> TE["target embedding<br/>B x 1 x E"]
    C --> CAT["concat<br/>B x 1 x (H + E)"]
    TE --> CAT
    CAT --> DEC
    DEC --> FC["Linear"]
    FC --> LOGITS["target logits<br/>B x vocab_target"]
```

## Attention 的形状推导

Bahdanau attention 在每个 decoder 时间步都会重新算一次。

已知：

```text
encoder_outputs / EO: (B, T_in, H)
decoder hidden / query: (1, B, H)
```

先把 decoder hidden 调整成带时间轴的 query：

```text
query.permute(1, 0, 2): (B, 1, H)
```

然后打分：

```text
W1(EO):    (B, T_in, H)
W2(query): (B, 1, H)
```

这里的 `+` 使用 broadcasting，`(B, 1, H)` 会沿 `T_in` 复制，得到：

```text
tanh(W1(EO) + W2(query)): (B, T_in, H)
V(...):                    (B, T_in, 1)
```

最后一个 `Linear(H, 1)` 也就是原资料里的 `V` 或最后一层 `FC`，它把每个输入位置的隐藏向量压成一个 score。对输入序列维度做 softmax：

```text
attention_weights = softmax(score, dim=1): (B, T_in, 1)
```

`attention_weights[b, :, 0]` 是第 `b` 个样本对所有输入词的注意力分布，所有非 padding 位置加起来约等于 1。

## 为什么加权求和后还是向量

`draft.md` 中“对多个向量做加权求和，结果仍是向量”的解释是准确的。容易混淆的点在于：如果加权对象是标量，结果是标量；如果加权对象是向量，结果就是同维度向量。

在代码中：

```python
context = torch.sum(attention_weights * encoder_outputs, dim=1)
```

形状变化是：

```text
attention_weights: (B, T_in, 1)
encoder_outputs:   (B, T_in, H)
相乘后:             (B, T_in, H)
沿 T_in 求和后:      (B, H)
```

也就是说，attention 权重只决定“每个输入位置占多少比例”，真正被混合的是每个位置的 encoder output 向量。`context_vector` 是一个长度为 `H` 的信息摘要，不是单个数字。

## 对 pic1 / pic2 的核实

`pic1.png` 展示的是基于 attention 的 seq2seq 思路：encoder 产生每个输入位置的 `encoder_outputs`，decoder 在每一步用当前隐藏状态和所有 encoder outputs 计算一个 `context_vector`，再与当前 decoder 输入一起生成目标词。这个总体结构是正确的。

`pic2.png` 中的记号也基本正确：

- `EO`：encoder 每个位置的输出，形状是 `(B, T_in, H)`。
- `H`：decoder 某一步的隐藏状态，在 PyTorch GRU 中常见形状是 `(1, B, H)`。
- `FC`：全连接层，PyTorch 中对应 `nn.Linear`。
- `X`：decoder 当前步输入，训练时通常是目标句子的上一个真实 token，推理时是上一步预测 token。

需要补充的细节：

1. `score = FC(tanh(FC(EO) + FC(H)))` 描述的是 Bahdanau/additive attention。这里 `FC(H)` 要先变成 `(B, 1, H)`，再通过 broadcasting 加到每个输入位置上。
2. 最后一层 `FC` 输出的是每个输入位置的一个 score，所以 score 形状是 `(B, T_in, 1)`，不是 `(B, T_in, H)`。
3. `attention_weights = softmax(score, axis=1)` 中 `axis=1` 是输入序列长度维度，也就是在所有源句 token 之间归一化。
4. `context = sum(attention_weights * EO, axis=1)` 是沿输入序列长度求和，输出形状是 `(B, H)`。
5. 实际训练时应 mask 掉 padding 位置。脚本里在 softmax 前把 padding score 设为 `-inf`，避免模型把注意力分给 `<pad>`。

## Teacher Forcing

训练 decoder 时，第 0 步输入 `<start>`，目标是预测第 1 个 token；下一步通常直接喂入目标句子的真实 token，这叫 teacher forcing。

```text
target: <start> i am here <end>

step 1 input: <start>  -> predict: i
step 2 input: i        -> predict: am
step 3 input: am       -> predict: here
step 4 input: here     -> predict: <end>
```

推理时没有真实答案可用，所以 decoder 的下一步输入来自上一步自己的预测。

## TensorFlow 与 PyTorch 的主要对应

| TensorFlow/Keras | PyTorch |
| --- | --- |
| `keras.layers.Embedding` | `nn.Embedding` |
| `keras.layers.GRU(return_sequences=True, return_state=True)` | `nn.GRU(batch_first=True)` |
| `tf.expand_dims(x, 1)` | `x.unsqueeze(1)` |
| `tf.concat([...], axis=-1)` | `torch.cat([...], dim=-1)` |
| `tf.nn.softmax(score, axis=1)` | `F.softmax(score, dim=1)` |
| `SparseCategoricalCrossentropy(from_logits=True)` | `F.cross_entropy(..., ignore_index=0)` |

## 与原 notebook 的差异

- 原 notebook 使用 `tf.keras.preprocessing.text.Tokenizer`；这里用一个很小的 `Vocabulary` 类完成同样的词表功能。
- 原 notebook 对 padding 的 loss 做 mask；这里用 `ignore_index=0` 忽略 `<pad>`。
- 这里额外在 attention softmax 前 mask source padding，更严谨。
- 原 notebook 固定 batch size 并手写 hidden 初始化；PyTorch 的 GRU 会在未传 hidden 时自动使用零初始状态。

## 本次训练记录

训练时间：2026-06-09 01:25 左右，容器内使用 CUDA。

执行命令：

```bash
docker compose exec dl-lab python seq2seq_attention_pytorch.py --num-examples 30000 --epochs 10 --batch-size 64 --embedding-dim 256 --hidden-size 1024 --print-every 100 --checkpoint seq2seq_attention_pytorch.pt --attention-plot attention.png --eval-output seq2seq_attention_eval.md --eval-examples 20
```

训练配置：

- 方向：Spanish -> English
- 训练/验证样例数：24000 / 6000
- source vocab：8438
- target vocab：4549
- max source length：16
- max target length：11
- batch size：64
- embedding dim：256
- hidden size：1024
- teacher forcing ratio：1.0

产物：

- `seq2seq_attention_pytorch.pt`：训练后的 checkpoint，约 81 MB。
- `attention.png`：对 `hace mucho frio aqui.` 的 attention 热力图。
- `seq2seq_attention_eval.md`：本次评估报告。

Loss 记录如下。这里的验证 loss 使用 `teacher_forcing_ratio=0.0` 计算，更接近推理时“上一步预测喂给下一步”的自回归条件，因此会比 teacher-forced validation loss 更严格。

| Epoch | Train Loss | Val Loss |
| --- | ---: | ---: |
| 1 | 2.5672 | 3.3508 |
| 2 | 1.1438 | 2.8969 |
| 3 | 0.5454 | 2.8470 |
| 4 | 0.2825 | 2.8568 |
| 5 | 0.1808 | 2.9333 |
| 6 | 0.1377 | 3.0318 |
| 7 | 0.1206 | 3.2111 |
| 8 | 0.1156 | 3.1156 |
| 9 | 0.1119 | 3.3226 |
| 10 | 0.1145 | 3.3696 |

从曲线看，train loss 下降很快；val loss 在第 3 到第 4 轮附近最低，后面逐渐上升，说明原 notebook 规模的 10 epoch 配置在这个划分上已有过拟合迹象。后续如果追求泛化，可以保存 best-val checkpoint、减少 epoch，或加入 dropout / weight decay。

训练结束后的单句推理：

```text
input: hace mucho frio aqui.
predicted: it s very cold here .
```

20 个验证集样例的推理评估：

- Exact match：0.2000
- Token F1：0.7337

部分样例：

| Source | Reference | Prediction | Token F1 |
| --- | --- | --- | ---: |
| ella cocina muy bien . | she cooks very well . | she cooks very well . | 1.0000 |
| ¿ era cierta su historia ? | was her story true ? | was his story true ? | 0.8000 |
| la noche estaba fresca . | the night was cool . | the night was cold . | 0.8000 |
| necesito encontrar mi lapicera . | i need to find my pen . | i need to find my pen . | 1.0000 |
| mira con atencion . | watch closely . | look at us . | 0.2857 |


## 理解 PyTorch `nn.GRU` 的返回值：`output` vs `h_n`

针对 `seq2seq_attention_pytorch.py` 中 `Decoder.forward` 的这一行：

```python
output, hidden = self.gru(final_input, hidden)
logits = self.fc(output.squeeze(1))
```

### 原注释哪里让人困惑？

原本的两行注释：
- `output`：包含所有时间步的最后一层隐藏状态，形状为 `(N, L, D * H_out)`（`batch_first=True`）
- `h_n`：包含最后一个时间步的所有层隐藏状态，形状为 `(D * num_layers, N, H_out)`

这两句话其实是 **PyTorch 官方文档的直译**，在 API 规格上**没有写错**，但对理解代码非常不友好，因为省略了三个关键背景：
1. 它没有说明这里的 `output` **不是**教材 RNN 图里经过输出层权重 $V$ 得到的 $O_t$；
2. 它用“最后一层 / 所有层”来区分两者，但当前代码里的 GRU 只有 1 层（`num_layers=1`），且 Decoder 每次只走 1 个时间步（`L=1`），导致看字面完全感受不到区别；
3. 它没有把通用公式落回当前 `Encoder` 和 `Decoder` 的具体张量形状上。

### 1. 对照 `rnn.png` 与 `gru.png`：最大误区在于 `output` 不是 $O_t$

![经典 RNN 结构与按时间线展开](./rnn.png)

看 `rnn.png` 时，很容易把 `output, hidden = self.gru(...)` 脑补成：
- `hidden` = 隐藏层 $S$（展开后的 $s_{t-1}, s_t, s_{t+1}$）
- `output` = 输出层 $O$（经过权重矩阵 $V$ 映射后的 $o_{t-1}, o_t, o_{t+1}$）

**这是不对的。** 再看 `gru.png`：

![GRU 单步单元内部结构](./gru.png)

在 `gru.png` 里，一个 GRU 单元接收两个输入：
- 上一时刻的隐状态 $\mathbf{H}_{t-1}$
- 当前时刻的输入 $\mathbf{X}_t$

内部经过重置门 $\mathbf{R}_t$、更新门 $\mathbf{Z}_t$ 和候选隐状态 $\tilde{\mathbf{H}}_t$ 计算后，**整个 GRU 单元只输出一个东西：当前时刻的新隐状态 $\mathbf{H}_t$**。

- PyTorch 的 `nn.GRU`（以及 `nn.RNN`、`nn.LSTM`）**内部并不包含 `rnn.png` 里的输出投影权重 $V$ 和输出层 $O$**。
- `rnn.png` 里的 $S_t \xrightarrow{V} O_t$，在代码中其实是 `self.gru(...)` 之后单独写的那一行全连接层：
  ```python
  logits = self.fc(output.squeeze(1))  # self.fc 就是 rnn.png 里的 V，logits 就是 O_t
  ```

所以，`nn.GRU` 返回的 **`output` 和 `h_n` 全都是隐状态 $\mathbf{H}$**，区别只在于它们**切取了隐状态的不同部分**。

### 2. 既然都是隐状态 $\mathbf{H}$，为什么要返回两个张量？

通用情况下，PyTorch 的 `nn.GRU` 可以在**两个方向**上展开：
1. **横向（时间维 $L$）**：对应 `rnn.png` 右半部分按时间线展开 $t = 1, 2, \dots, L$。
2. **纵向（层数维 `num_layers`）**：把多个 GRU 叠起来（第 1 层的隐状态 $\mathbf{H}_t^{(1)}$ 当作第 2 层的输入 $\mathbf{X}_t^{(2)}$；`rnn.png` 只画了单层 `num_layers = 1`）。
   > 注：如果开启双向 `bidirectional=True`，则 $D = 2$；本项目默认单向，$D = 1$。

把整个 GRU 算出来的所有隐状态排成一张 **「层数 × 时间步」二维网格**：

```text
                      t = 1         t = 2        ...        t = L
第 num_layers 层:   H_1^(top)     H_2^(top)      ...      H_L^(top)   <-- output（最顶层、所有时间步）
      ...              ...           ...                     ...
第 2 层:            H_1^(2)       H_2^(2)        ...      H_L^(2)
第 1 层:            H_1^(1)       H_2^(1)        ...      H_L^(1)
                                                             ^
                                                             |
                                                            h_n（所有层、最后一个时间步 t = L）
```

PyTorch 这样设计的原因：
- **`output`（网格最上面一行）**：取**最顶层（最后一层）**在**所有时间步 $t=1 \dots L$** 的隐状态，形状 `(N, L, D * H_out)`（`batch_first=True` 时）。下游模块（如 Attention、线性分类头 `self.fc`）需要的是每个时间步的最高层语义表示，所以用 `output`。
- **`h_n`（网格最右边一列）**：取**最后一个时间步 $t = L$** 在**所有层**的隐状态，形状 `(D * num_layers, N, H_out)`。如果之后还要继续往前推下一步，**每一层**都必须接上自己上一时刻的隐状态 $\mathbf{H}_{t-1}^{(l)}$，所以需要 `h_n`。
- **两者的重叠**：单向（$D = 1$）时，网格右上角的 $\mathbf{H}_L^{(\text{top})}$ 同时属于最顶层和最后一步，因此 `output[:, -1, :]` 与 `h_n[-1, :, :]` 数值完全相同。

### 3. 落回本项目代码：`Encoder` vs `Decoder` 对比

本项目里的 Encoder 和 Decoder 都使用默认配置：`num_layers = 1`、`bidirectional = False`（$D = 1$）。

| 位置 | 序列长度 $L$ | `output` 形状与含义 | `hidden` (`h_n`) 形状与含义 | 两者关系 |
| :--- | :--- | :--- | :--- | :--- |
| **`Encoder.forward`**（第 198 行） | $L = T_{\text{in}}$（整句源语言长度） | `(B, T_in, H)`：整条时间线 $[\mathbf{H}_1, \dots, \mathbf{H}_{T_{\text{in}}}]$，交给 Attention 计算上下文向量 | `(1, B, H)`：仅保留最后一步 $\mathbf{H}_{T_{\text{in}}}$，作为 Decoder 的初始隐状态 $\mathbf{H}_0$ | `outputs[:, -1, :] == hidden[0]` |
| **`Decoder.forward`**（第 260 行） | **$L = 1$**（外层 `for` 循环每次只喂 1 个 token） | `(B, 1, H)`：当前这一步的 $[\mathbf{H}_t]$ | `(1, B, H)`：当前这一步的 $[\mathbf{H}_t]$ | **数值完全一模一样**，仅维度顺序不同：`output.squeeze(1) == hidden.squeeze(0)` |

在 `Decoder.forward` 里，因为 `num_layers = 1` 且 `L = 1`，上面的二维网格退化成了一个 **1 × 1 的格子**——也就是把 `gru.png` 里的单个 GRU 单元**只执行了一步**。此时 `output` 和 `hidden` 装的是**完全相同的同一个张量 $\mathbf{H}_t$**，只是形状分别是 `(B, 1, H)` 和 `(1, B, H)`。代码仍然把它们分开用，出于**语义分工与可扩展性**（如果以后改成 `num_layers = 2`，代码不用大改）：
- `output.squeeze(1)`（形状 `(B, H)`）送入 `self.fc`（即 `rnn.png` 的 $V$），输出当前步的词表打分 `logits`（$O_t$）。
- `hidden`（形状 `(1, B, H)`）原样返回，在下一步解码时作为 $\mathbf{H}_{t-1}$ 传回 `self.gru`（同时传给 `self.attention` 作为 `query`）。


### 4. 逐维拆解：为什么 `L = 1`，以及 `(B, 1, H)` 与 `(1, B, H)` 各个位置分别代表什么？

#### 4.1 为什么 Decoder 这里 `L = 1`？（一步步看张量怎么来的）

在 `Seq2SeqAttention.forward` 里（第 295–304 行）：
- **Encoder** 拿到的是整条源语言句子 `source`，形状 `(B, T_in)`，所以可以一次性把所有 `T_in` 个词丢给 `self.gru`（内部按时间步自动跑 `T_in` 步，此时 `L = T_in`）。
- **Decoder** 不能一次性跑完整个目标句，因为每生成 1 个词都要用**最新的 `hidden`** 重新算一次 Attention（而且推理时下一步的输入词还要等上一步预测出来才知道）。所以外层写了一个 Python 循环 `for t in range(1, target_length):`，每次只喂给 `Decoder` **1 个词**：
  1. `decoder_input`：形状 `(B, 1)` —— `B` 句话，每句只有**当前这 1 个 token**。
  2. `embedded = self.embedding(current_token)`：形状 `(B, 1, E)` —— 把那 1 个 token id 查表成 `E` 维向量。
  3. `context.unsqueeze(1)`：形状 `(B, 1, H)` —— 当前步算出的上下文向量，补出长度为 1 的时间维。
  4. `final_input = torch.cat([context.unsqueeze(1), embedded], dim=-1)`：形状 `(B, 1, H + E)`。

注意 `final_input` 的第 1 维是 `1`——因为 `self.gru` 设置了 `batch_first=True`，它把输入形状解读为 `(batch_size, seq_len, input_size)`，所以这里 `seq_len`（即 `L`）就是 `1`。对 `self.gru` 而言，这等价于“只跑 1 个时间步”，也就是把 `gru.png` 里的那个 GRU 单元只执行 1 次。

#### 4.2 四个张量各个维度的精确含义

执行 `output, hidden = self.gru(final_input, hidden)` 时，输入与输出的 4 个三维张量，**每个轴（第 0 / 1 / 2 维）分别对应什么**：

| 张量 | 形状 | 第 0 维（axis 0） | 第 1 维（axis 1） | 第 2 维（axis 2） |
| :--- | :--- | :--- | :--- | :--- |
| **输入 `final_input`** | `(B, 1, H + E)` | **样本维 `B`**（第 `b` 句话） | **时间步维 `L = 1`**（当前只有 1 步） | **输入特征维 `H + E`**（context + embedding） |
| **输入 `hidden` (`h_0`)** | `(1, B, H)` | **层数×方向维 `D * num_layers = 1`** | **样本维 `B`**（第 `b` 句话） | **隐状态维 `H`**（上一时刻 $\mathbf{H}_{t-1}$） |
| **输出 `output`** | `(B, 1, H)` | **样本维 `B`**（第 `b` 句话） | **时间步维 `L = 1`**（本步只有 1 步） | **隐状态维 `D * H = H`**（新隐状态 $\mathbf{H}_t$） |
| **输出 `hidden` (`h_n`)** | `(1, B, H)` | **层数×方向维 `D * num_layers = 1`** | **样本维 `B`**（第 `b` 句话） | **隐状态维 `H`**（新隐状态 $\mathbf{H}_t$） |

> **关键细节**：为什么 `output` 的 `B` 在第 0 维，而 `hidden` 的 `B` 在第 1 维？
> 这是 **PyTorch `nn.GRU` 的硬性接口规定**：`batch_first=True` **只影响 `input` 和 `output`**（把它们从 `(L, B, *)` 变成 `(B, L, *)`），**永远不影响 `h_0` 和 `h_n`**（`h_0` / `h_n` 始终保持 `(D * num_layers, B, H)`）。
>
> 所以 `(B, 1, H)` 里的 `1` 和 `(1, B, H)` 里的 `1` **虽然数值都是 1，但物理含义完全不同**：
> - `output` `(B, 1, H)` 里的 `1` 代表 **时间步数 `L = 1`**；
> - `hidden` `(1, B, H)` 里的 `1` 代表 **堆叠层数×方向数 `D * num_layers = 1`**。

#### 4.3 对照 `gru.png`：底层其实只算了一个 `(B, H)`

把 `gru.png` 放大到一个 batch（同时算 `B` 句话，每句话独立并行）来看：
- 传入的 $\mathbf{X}_t$ 本质上是 `B` 个长度为 `H + E` 的向量，即 `(B, H + E)`（包了一层 `L=1` 变成 `(B, 1, H + E)`）。
- 传入的 $\mathbf{H}_{t-1}$ 本质上是 `B` 个长度为 `H` 的向量，即 `(B, H)`（包了一层 `layer=1` 变成 `(1, B, H)`）。
- `gru.png` 内部按公式算完 1 步后，得到的结果 $\mathbf{H}_t$ 本质上就是 **`B` 个长度为 `H` 的向量，形状 `(B, H)`**。
- 最后 PyTorch 按接口约定，把**这同一份 `(B, H)` 的结果**分别套上不同的壳返回给你：
  - 在第 1 维套上时间轴 `L = 1` $\rightarrow$ `output`，形状 `(B, 1, H)`；
  - 在第 0 维套上层数轴 `num_layers = 1` $\rightarrow$ `hidden`，形状 `(1, B, H)`。

#### 4.4 举个具体数字例子（一眼看穿）

假设 `B = 2`（一个 batch 有 2 句话），`H = 3`（隐状态向量长度为 3），`L = 1`，`num_layers = 1`，`D = 1`。
假设这一步 `gru.png` 算完后：
- 第 0 句话的新隐状态 $\mathbf{H}_t^{(b=0)} = [0.1,\ 0.2,\ 0.3]$
- 第 1 句话的新隐状态 $\mathbf{H}_t^{(b=1)} = [0.4,\ 0.5,\ 0.6]$

那么 `self.gru` 返回的两个张量长这样：

```python
# output: 形状 (B=2, L=1, H=3) —— 按 [第几句话, 第几个时间步, 第几个特征] 索引
output = [
    [[0.1, 0.2, 0.3]],   # output[0, 0, :] -> 第 0 句话，第 0 个时间步
    [[0.4, 0.5, 0.6]],   # output[1, 0, :] -> 第 1 句话，第 0 个时间步
]

# hidden (h_n): 形状 (layer=1, B=2, H=3) —— 按 [第几层, 第几句话, 第几个特征] 索引
hidden = [
    [                    # 第 0 层
        [0.1, 0.2, 0.3], # hidden[0, 0, :] -> 第 0 层，第 0 句话
        [0.4, 0.5, 0.6], # hidden[0, 1, :] -> 第 0 层，第 1 句话
    ]
]
```

对照索引就彻底清楚了：
- 第 0 句话：`output[0, 0, :]` 和 `hidden[0, 0, :]` 都是 `[0.1, 0.2, 0.3]`；
- 第 1 句话：`output[1, 0, :]` 和 `hidden[0, 1, :]` 都是 `[0.4, 0.5, 0.6]`；
- 去掉各自那个长度为 `1` 的维度后：
  - `output.squeeze(1)`（去掉第 1 维 `L=1`）$\rightarrow$ `[[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]`，形状 `(2, 3)`；
  - `hidden.squeeze(0)`（去掉第 0 维 `layer=1`）$\rightarrow$ `[[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]]`，形状 `(2, 3)`；
- 甚至直接做转置 `output.transpose(0, 1)`，得到的张量在形状和数值上都与 `hidden` 完全一致。


## 完整端到端流程（除注意力机制以外的全部环节）

下面按 `seq2seq_attention_pytorch.py` 中 `main()` 的实际执行顺序，把 **数据预处理 → 词表与批次构建 → 训练与验证循环 → 模型保存 → 推理与自动评估** 串起来讲清楚（省略你已经掌握的 Bahdanau Attention 内部细节）。

### 0. 全局执行主线（`main()`，L595–L704）

```mermaid
flowchart TD
    A["1. 读取与文本清洗<br/>load_sentence_pairs / preprocess_sentence"] --> B["2. 划分 train/val & 仅用训练集建词表<br/>split_pairs / Vocabulary.build"]
    B --> C["3. 变长 Dataset + 动态 Padding 组 batch<br/>TranslationDataset / collate_batch / DataLoader"]
    C --> D["4. 训练与验证循环（每个 epoch）<br/>train_one_epoch & evaluate_loss"]
    D --> E["5. 保存 Checkpoint<br/>torch.save（权重 + 词表 + 超参）"]
    E --> F["6. 推理、画图与自动评估<br/>translate / plot_attention / evaluate_translations / write_eval_report"]
```

脚本入口还先做了两件准备：
- **命令行参数解析**（`build_arg_parser`，L573–L592）：集中管理数据量、epoch、batch size、学习率、teacher forcing 比例、输出路径等；若传入 `--shape-demo` 只打印维度示例后直接退出。
- **固定随机种子与设备选择**（L34, L601–L602）：`DEVICE` 自动选 `cuda` 或 `cpu`；`random.seed(args.seed)` 和 `torch.manual_seed(args.seed)` 保证数据切分、权重初始化尽量可复现。

---

### 1. 数据读取与文本清洗（L41–L58, L145–L165）

#### 1.1 读取平行语料（`load_sentence_pairs`，L145–L165）
- 读取 `data_spa_en/spa.txt`，原始每行用制表符 `\t` 分隔为 `English \t Spanish`（后面可能还有版权注释列，所以用 `[:2]` 只取前两列）。
- `num_examples` 截取前 $N$ 行（注意 `spa.txt` 本身大致按句子由短到长排序，所以取前 30000 行多为短句，容易快速收敛）。
- `reverse = not args.english_to_spanish` 默认为 `True`，把 `(spanish, english)` 设为 `(source, target)`，即「西班牙语 $\rightarrow$ 英语」。

#### 1.2 单句清洗（`unicode_to_ascii` & `preprocess_sentence`，L41–L58）

以一句真实的西班牙语 `"¿Hace mucho frío aquí?"` 为例，看每一步正则在干什么：

| 步骤 | 代码 | 结果 | 目的 |
| :--- | :--- | :--- | :--- |
| 原始句 | — | `"¿Hace mucho frío aquí?"` | — |
| 1. 小写+去空白 | `.lower().strip()` | `"¿hace mucho frío aquí?"` | 避免 `Hace` 和 `hace` 占两个词表项 |
| 2. 去重音符号 | `unicode_to_ascii(...)` | `"¿hace mucho frio aqui?"` | Unicode `NFD` 把 `í` 拆成 `i` + 组合音标（类别 `Mn`），滤掉 `Mn`，大幅减少西班牙语词形分裂 |
| 3. 标点独立成词 | `re.sub(r"([?.!,¿])", r" \1 ", ...)` | `" ¿ hace mucho frio aqui ? "` | 让 `aqui?` 拆成 `aqui` 和 `?`，避免标点黏在单词上污染词表 |
| 4. 清理其他字符 | `re.sub(r"[^a-zA-Z?.!,¿]+", " ", ...)` | `" ¿ hace mucho frio aqui ? "` | 只保留字母与指定标点，其余（如数字、撇号 `'`）变空格；这也是为什么英文 `it's` 会变成 `it s` |
| 5. 加起止边界符 | `f"{START_TOKEN} {sentence} {END_TOKEN}"` | `"<start> ¿ hace mucho frio aqui ? <end>"` | 告诉 Decoder 何时开始生成、何时停下 |

---

### 2. 数据切分与词表构建（L61–L114, L168–L184）

#### 2.1 先切分，再只用训练集建词表（防数据泄漏）
- `split_pairs`（L168–L184）：用局部 `random.Random(seed)` 打乱下标，按 80% / 20% 切分为 `train` 和 `val`（不会污染全局随机状态）。
- **关键工程习惯**（L616–L617）：
  ```python
  source_vocab = Vocabulary.build(train_source)
  target_vocab = Vocabulary.build(train_target)
  ```
  **绝对不用验证集建词表**。验证集里如果出现训练集没见过的生词（OOV），编码时会自动落到 `<unk>`，从而真实模拟线上推理遇到未知词的情况。

#### 2.2 词表 `Vocabulary`（L61–L114）
内部维护双向映射 `token_to_id: dict[str, int]` 和 `id_to_token: list[str]`：
- **前 4 个 ID 写死保留**，和全脚本的特殊逻辑严格对应：
  - `0: <pad>` —— 与 `nn.Embedding(..., padding_idx=0)`、`pad_sequence(..., padding_value=0)`、注意力掩码 `source != 0`、损失函数 `ignore_index=0` **四处严格对齐**；
  - `1: <start>` —— Decoder 第 0 步输入；
  - `2: <end>` —— 推理循环遇到它就 `break`；
  - `3: <unk>` —— 未知词兜底。
- 其余词通过 `Counter.most_common()` 按词频从高到低依次编号 `4, 5, ...`。
- `encode(sentence)`：按空格切分，逐词查 `token_to_id.get(token, self.unk_id)` 得到 `list[int]`。
- `decode(ids)`：把 ID 转回词，**一遇到 `<end>` 立即停止**，并跳过 `<pad>` 和 `<start>`，最后用空格拼回字符串。

---

### 3. Dataset、动态 Padding 与 DataLoader（L116–L143, L618–L633）

#### 3.1 `TranslationDataset`（L116–L133）
- 初始化时把每条源句和目标句都编码成一维 `torch.long` 张量存在内存列表里。
- 此时**不做 padding**，每条样本保留自己的真实长度（变长）。

#### 3.2 `collate_batch`：按 Batch 动态 Padding（L136–L142）
GPU 矩阵计算要求同一个 batch 里的句子长度一致。`DataLoader` 每抽出 `batch_size` 条样本，就调用 `collate_batch`：
```python
source_batch, target_batch = zip(*batch)
source = pad_sequence(source_batch, batch_first=True, padding_value=0)
target = pad_sequence(target_batch, batch_first=True, padding_value=0)
```
- **好处（动态 Padding）**：只补齐到**当前 batch 内最长句子的长度**，而不是全数据集的全局最大长度，省显存也减少无效计算步数。
- 返回的两个稠密张量形状分别为 `(B, T_in_of_this_batch)` 和 `(B, T_out_of_this_batch)`。

#### 3.3 训练集与验证集 `DataLoader` 的配置差异（L620–L633）
- **`train_loader`**：`shuffle=True`（每轮打乱顺序，避免按长度或样本顺序过拟合）、`drop_last=True`（丢弃末尾不足 `batch_size` 的零头 batch，让每次梯度更新的样本数稳定）。
- **`val_loader`**：`shuffle=False`、`drop_last=False`（验证集必须完整评估所有样本，不能丢弃最后几条）。

---

### 4. 训练与验证全流程（L293–L373, L642–L668）

#### 4.1 `Embedding` 的 `padding_idx=0`（L190, L232）
Encoder 和 Decoder 的 `nn.Embedding(..., padding_idx=0)` 都指定了 `padding_idx=0`：
- ID 为 `0`（`<pad>`）查出来的词向量恒为全 0，并且在反向传播时**不更新第 0 行权重**，防止 padding 位混入语义噪声。

#### 4.2 整体前向传播：`Seq2SeqAttention.forward`（L305–L329）
把 Encoder 和 Decoder 串起来的完整一步：
1. 生成源句有效位置掩码：`source_mask = source != 0`（真实词为 `True`，`<pad>` 为 `False`）。
2. 调用一次 `self.encoder(source)`，得到 `encoder_outputs` `(B, T_in, H)` 和最终隐状态 `hidden` `(1, B, H)`。
3. 准备 Decoder 第 0 步输入：`decoder_input = target[:, 0].unsqueeze(1)` —— 形状 `(B, 1)`，里面全是 `<start>` 的 ID。
4. 进入 `for t in range(1, target_length):`（共走 `T_out - 1` 步）：
   - 调用 `self.decoder(decoder_input, hidden, encoder_outputs, source_mask)` 得到当前步词表打分 `logits` `(B, V_tgt)` 和更新后的 `hidden` `(1, B, H)`；
   - 把 `logits` 追加到 `logits_by_step`；
   - **Teacher Forcing 决策**（L323–L325）：
     ```python
     use_teacher = random.random() < teacher_forcing_ratio
     next_token = target[:, t] if use_teacher else logits.argmax(dim=-1)
     decoder_input = next_token.unsqueeze(1)
     ```
     - 若 `use_teacher` 为真，下一步直接喂目标句的真实第 `t` 个词；
     - 否则喂模型自己刚刚猜的最高分词 `logits.argmax(dim=-1)`。
5. 循环结束，`torch.stack(logits_by_step, dim=1)` 把 `T_out - 1` 个 `(B, V_tgt)` 拼成 `(B, T_out - 1, V_tgt)` 返回。

#### 4.3 错位对齐与掩码交叉熵：`masked_loss`（L331–L338）
```python
return F.cross_entropy(
    logits.reshape(-1, logits.size(-1)),
    target[:, 1:].reshape(-1),
    ignore_index=0,
)
```
这里有三个关键设计：
1. **为什么要和 `target[:, 1:]` 对齐（错开一位）？**
   输入 `<start>`（位置 `0`）时，模型要预测的是第 `1` 个词；输入第 `t-1` 个词时，预测的是第 `t` 个词；`<start>` 本身从不需要被预测。所以 `logits` 的 `T_out - 1` 个时间步，正好一对一对齐 `target[:, 1:]`。
2. **为什么要先 `reshape`？**
   `F.cross_entropy` 要求输入是 `(样本数, 类别数)` 的 2D 张量，标签是 `(样本数,)` 的 1D 张量。这里把 batch 维和时间维压平：
   - `logits`：`(B, T_out - 1, V_tgt)` $\rightarrow$ `(B * (T_out - 1), V_tgt)`
   - `target[:, 1:]`：`(B, T_out - 1)` $\rightarrow$ `(B * (T_out - 1),)`
3. **为什么用 `ignore_index=0` 且 `Decoder.fc` 不加 `softmax`？**
   - `ignore_index=0` 让 PyTorch 自动忽略所有标签为 `<pad>`（id=0）的位置，既不算它们的损失，也不把它们算进求平均的分母；
   - `F.cross_entropy` 内部已经融合了 `log_softmax + nll_loss`（数学上等价但数值更稳定，不会指数溢出），所以模型最后一层直接输出原始未归一化分数 `logits` 即可。

#### 4.4 单轮训练：`train_one_epoch`（L341–L361）
标准的 PyTorch 五步训练循环（使用 `Adam(lr=1e-3)`）：
1. `model.train()`：切到训练模式（虽本项目暂未加 Dropout/BatchNorm，但保持规范）。
2. `source, target = source.to(DEVICE), target.to(DEVICE)`：把当前 batch 搬到 GPU。
3. `optimizer.zero_grad(set_to_none=True)`：清空上一 batch 的残余梯度（`set_to_none=True` 直接释放梯度张量引用，比逐元素填 0 更省开销）。
4. `logits = model(...)` $\rightarrow$ `loss = masked_loss(logits, target)` $\rightarrow$ `loss.backward()`：反向传播（沿时间展开自动执行 BPTT，梯度经 Decoder、Attention 一路传回 Encoder 和两个 Embedding 表）。
5. `optimizer.step()`：Adam 按梯度更新全部可训练参数。

> **细节**：累计 `total_loss += loss.item()` 时必须调用 `.item()` 转成普通 Python 浮点数，否则会把每个 batch 的整个计算图留在显存里导致 OOM。

#### 4.5 验证：`evaluate_loss`（L364–L372）
- 装饰器 `@torch.no_grad()` 关闭自动求导（不保存前向中间激活值，大幅省显存并提速），并调用 `model.eval()`。
- **最重要的一行**（L370）：
  ```python
  logits = model(source, target, teacher_forcing_ratio=0.0)
  ```
  验证时强行关闭 Teacher Forcing（`ratio=0.0`），让模型完全靠自己上一步的预测往下走。因为一步猜错可能带偏后面整句（**曝光偏差 / Exposure Bias**），所以这里的 `val_loss` 会比训练 loss 严格得多，也更能提前暴露过拟合。

---

### 5. Checkpoint 保存（L669–L676）

训练全部 epoch 结束后，打包保存为 `.pt` 文件：
```python
checkpoint = {
    "model": model.state_dict(),
    "source_vocab": source_vocab,
    "target_vocab": target_vocab,
    "args": vars(args),
}
torch.save(checkpoint, args.checkpoint)
```
**为什么要把词表和 `args` 一起存下来？**
- `model.state_dict()` 只存了参数权重矩阵（如 `Embedding` 第 42 行的向量），不包含模型结构，也不知道 ID `42` 对应哪个单词；
- 下次加载推理时，必须用当时同一份 `args`（拿到 `embedding_dim`、`hidden_size`）重建模型结构，再用同一份 `source_vocab` / `target_vocab` 编解码，ID 才能完全对上。

---

### 6. 推理、可视化与自动评估（L375–L556, L678–L703）

#### 6.1 单句自回归推理：`translate`（L375–L415）
训练时知道目标句 `target` 及其长度 `T_out`，但真正翻译时**不知道答案也不知道译文有多长**，所以推理单独写了 `translate`：
1. `@torch.no_grad()` + `model.eval()`。
2. 对输入字符串跑一遍完全相同的 `preprocess_sentence` + `source_vocab.encode`，外面包一层 `[]` 凑成 `batch_size = 1` 的张量 `(1, T_in)`。
3. 跑一次 `model.encoder(source_ids)` 拿到 `encoder_outputs` 和初始 `hidden`。
4. 初始化 `decoder_input = [[target_vocab.start_id]]`（形状 `(1, 1)`）。
5. 最多循环 `max_target_length` 步（防止模型死循环停不下来）：
   - 调一步 `model.decoder`，拿到 `logits` `(1, V_tgt)`、新 `hidden` 和 `attention_weights` `(1, T_in, 1)`；
   - **贪心解码（Greedy Decoding）**：`predicted_id = int(logits.argmax(dim=-1).item())`，每步直接选分数最高的词；
   - 把当前步的注意力向量 `attention_weights.squeeze(0).squeeze(-1).cpu()` 存到 `attention_rows`；
   - **提前终止**：若 `predicted_id == target_vocab.end_id`，立刻 `break`；
   - 否则把 `[[predicted_id]]` 作为下一步的 `decoder_input` 继续循环。
6. 用 `target_vocab.decode(predicted_ids)` 转回译文字符串，并把 `attention_rows` 堆叠成 `(生成步数, T_in)` 的二维矩阵返回。

> **小细节**：第 404–406 行是先 `attention_rows.append(...)` 再判断 `if predicted_id == end_id: break`，因此返回矩阵 `attention` 的行数包含预测 `<end>` 的那一步（比去掉 `<end>` 后的 `predicted_tokens` 多 1 行），`plot_attention` 画图时用 `matshow` 显示整个矩阵，并给前 `len(predicted_tokens)` 行贴上词标签。

#### 6.2 注意力热力图：`plot_attention`（L541–L555）
用 `matplotlib` 的 `ax.matshow(attention.numpy(), cmap="viridis")` 把二维权重矩阵渲染成热力图，横轴是 `source_tokens`（旋转 90 度防重叠），纵轴是 `predicted_tokens`，保存为 `attention.png` 并调用 `plt.close(fig)` 释放图形内存。

#### 6.3 自动评估与报告生成：`evaluate_translations`、`token_f1`、`write_eval_report`（L418–L538）
在验证集前 `eval_examples` 条样本上逐句调用 `translate`，先用 `strip_boundary_tokens` 去掉 `<start>/<end>/<pad>`，然后计算两项指标：
1. **Exact Match（精确匹配率）**：`prediction == reference`，整句一字不差才计 `1.0`，否则 `0.0`（非常严苛）。
2. **Token F1（词级多重集 F1）**（L424–L442）：
   - 用 `Counter(ref_tokens)` 统计参考译文每个词的出现次数，遍历预测词统计交集个数 `overlap`（命中一次减 1，防止模型靠重复输出同一个高频词刷分）；
   - 计算精确率 $P = \frac{\text{overlap}}{|\text{pred}|}$、召回率 $R = \frac{\text{overlap}}{|\text{ref}|}$ 和调和平均 $\text{F1} = \frac{2PR}{P + R}$；
   - 相比 Exact Match，Token F1 能区分“错了一个代词”（如 `was his story true ?` vs `was her story true ?`，F1 = `0.80`）和“完全翻偏”（F1 = `0.28`）。
3. 最后 `write_eval_report` 把本次配置、每轮 `train_loss / val_loss`、整体指标和逐句翻译对照表输出为 Markdown 报告 `seq2seq_attention_eval.md`。

---

### 7. 从这份教学代码到工业实战的 4 个常见进阶点

当前脚本为了贴近原 TF2 教学 notebook 保持了极简结构，如果要进一步提升效果，通常会在以下 4 处做增强：
1. **保存 Best Checkpoint 而非最后一轮**：从本笔记上方的训练记录可见，第 3–4 轮 `val_loss` 最低，到第 10 轮已明显过拟合；实战中通常监控 `val_loss`，仅在刷新历史最低时保存权重（或配合 Early Stopping）。
2. **梯度裁剪（Gradient Clipping）**：RNN/GRU 在较长序列上容易梯度爆炸，通常在 `loss.backward()` 和 `optimizer.step()` 之间加一行 `nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)`。
3. **Beam Search 替代贪心解码**：`translate` 里每步只取 `argmax` 可能陷入局部最优；保留 top-$k$ 条候选路径的 Beam Search 通常能明显提高译文流畅度。
4. **Scheduled Sampling / 正则化**：训练期全程 `teacher_forcing_ratio=1.0` 会加剧训练与推理的分布差异，实战中常随 epoch 逐步衰减 `teacher_forcing_ratio`，并在 Embedding / GRU 之间加入 Dropout 或在 Adam 中加入 `weight_decay`。
