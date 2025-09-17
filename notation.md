深度学习常见公式与符号（补充版 · Markdown 可渲染）

说明：本补充版聚焦深度学习常用记号与公式，涵盖损失函数、优化器、归一化/正则、卷积/注意力、生成模型、RNN、指标与数值稳定技巧等。所有公式均用 $...$ 或 $$...$$ 包裹，便于渲染。

⸻

0) 记号约定（增补）
	•	数据/标签与模型：$\mathcal{D}={(\mathbf{x}i,y_i)}{i=1}^N$，模型 $f_\theta$，参数 $\theta$
	•	批处理：第 $t$ 步小批 $\mathcal{B}_t$，大小 $|\mathcal{B}_t|=B$
	•	形状示例：$\mathbf{X}\in\mathbb{R}^{B\times L\times d}$（批×序列×特征）
	•	拼接/广播/逐元素：$[\mathbf{a};\mathbf{b}]$、自动扩展、$f(\mathbf{x})$（按元素）

⸻

1) 常见损失函数（补充）

1.1 交叉熵（logits 输入）
$$
L_{\text{CE}}
=-\frac{1}{N}\sum_{i=1}^N \log\frac{e^{z_{i,y_i}}}{\sum_{k=1}^{K}e^{z_{i,k}}}
\quad\text{其中}\ \mathbf{z}_i\in\mathbb{R}^K
$$

1.2 二分类（logit 形式，数值稳定）
$$
L_{\text{BCE-logit}}
=\frac{1}{N}\sum_{i=1}^N \log!\big(1+e^{-t_i z_i}\big),\ \ t_i\in{-1,1}
$$

1.3 均方误差（MSE）
$$
L_{\text{MSE}}=\frac{1}{N}\sum_{i=1}^{N}|\hat{\mathbf{y}}_i-\mathbf{y}_i|_2^2
$$

1.4 Huber 损失（对异常更鲁棒）
$$
L_\delta(r)=
\begin{cases}
\frac{1}{2}r^2,& |r|\le\delta\
\delta\big(|r|-\frac{1}{2}\delta\big),& |r|>\delta
\end{cases}
\quad r=\hat{y}-y
$$

1.5 标签平滑（Label Smoothing）
$$
\mathbf{y}’=(1-\varepsilon),\mathbf{y}+\frac{\varepsilon}{K}\mathbf{1}
$$

1.6 Focal Loss（长尾）
$$
L_{\text{focal}}=-\alpha(1-p_t)^\gamma\log p_t,\quad
p_t=
\begin{cases}
p,& y=1\
1-p,& y=0
\end{cases}
$$

1.7 Triplet / InfoNCE（对比学习）
$$
L_{\text{triplet}}=\big[d(\mathbf{a},\mathbf{p})-d(\mathbf{a},\mathbf{n})+\alpha\big]+,
\quad
L{\text{InfoNCE}}=-\log\frac{\exp(\operatorname{sim}(\mathbf{h}_i,\mathbf{h}_i^+)/\tau)}{\sum_j \exp(\operatorname{sim}(\mathbf{h}_i,\mathbf{h}_j)/\tau)}
$$

1.8 知识蒸馏（KD）
$$
L=(1-\alpha),\mathrm{CE}(\mathbf{y},\mathbf{p}_s)
+\alpha T^2,\mathrm{CE}!\big(\operatorname{softmax}(\mathbf{z}_t/T),,\operatorname{softmax}(\mathbf{z}_s/T)\big)
$$

⸻

2) 优化与学习率（补充）

2.1 SGD（含动量/纳斯捷罗夫）
$$
\mathbf{v}t=\mu\mathbf{v}{t-1}+\nabla_\theta L_t,\quad
\theta_{t+1}=\theta_t-\eta,\mathbf{v}t
$$
Nesterov：先看一眼 $\theta_t-\eta\mu\mathbf{v}{t-1}$ 再计算梯度。

2.2 Adam / AdamW
$$
m_t=\beta_1 m_{t-1}+(1-\beta_1)g_t,\ 
v_t=\beta_2 v_{t-1}+(1-\beta_2)g_t^2
$$
$$
\hat{m}_t=\frac{m_t}{1-\beta_1^t},\ \hat{v}t=\frac{v_t}{1-\beta_2^t},\
\theta{t+1}=\theta_t-\eta\frac{\hat{m}_t}{\sqrt{\hat{v}_t}+\epsilon}
$$
AdamW 将权重衰减与梯度解耦：$\ \theta\leftarrow \theta-\eta\lambda\theta$（独立一步）。

2.3 学习率调度：Warmup + 余弦退火
$$
\eta_t=
\begin{cases}
\eta_{\max}\cdot \dfrac{t}{T_{\mathrm{warm}}}, & t<T_{\mathrm{warm}}\[6pt]
\eta_{\min}+\dfrac{1}{2}(\eta_{\max}-\eta_{\min})!\left(1+\cos \dfrac{\pi (t-T_{\mathrm{warm}})}{T-T_{\mathrm{warm}}}\right), & t\ge T_{\mathrm{warm}}
\end{cases}
$$

⸻

3) 归一化、正则与随机化（补充）

3.1 BatchNorm
$$
\hat{x}=\frac{x-\mu_{\mathcal{B}}}{\sqrt{\sigma_{\mathcal{B}}^2+\epsilon}},\quad
y=\gamma,\hat{x}+\beta
$$

3.2 LayerNorm / RMSNorm
$$
\text{LN: }\ \hat{\mathbf{x}}=\frac{\mathbf{x}-\mu}{\sqrt{\sigma^2+\epsilon}},\quad
\text{RMSNorm: }\ \hat{\mathbf{x}}=\frac{\mathbf{x}}{\sqrt{\tfrac{1}{d}\sum_i x_i^2+\epsilon}}
$$

3.3 Dropout / DropPath（Stochastic Depth）
$$
\tilde{\mathbf{h}}=\mathbf{h}\odot \mathbf{m},\ \ m_i\sim \operatorname{Bernoulli}(p)
$$

3.4 L1/L2/弹性网
$$
\text{L1: }\lambda|\theta|_1,\quad
\text{L2: }\lambda|\theta|_2^2,\quad
\text{Elastic: }\lambda_1|\theta|_1+\lambda_2|\theta|_2^2
$$

⸻

4) 卷积与尺寸/感受野（补充）

4.1 1D 卷积（离散）
$$
(f*g)[t]=\sum_{\tau} f[\tau]\ g[t-\tau]
$$

4.2 输出尺寸（单维）（核 $k$，步长 $s$，填充 $p$，扩张 $d$）
$$
o=\left\lfloor \frac{n+2p-d,(k-1)-1}{s}+1 \right\rfloor,\quad
k_{\mathrm{eff}}=d,(k-1)+1
$$

4.3 感受野（逐层叠加，单维）
若第 $l$ 层核大小 $k_l$、步长 $s_l$，则
$$
\text{RF}l=\text{RF}{l-1}+(k_l-1)\prod_{j=1}^{l-1}s_j,\quad \text{RF}_1=k_1
$$

⸻

5) 注意力与 Transformer（补充）

5.1 缩放点积注意力
$$
\mathrm{Attn}(\mathbf{Q},\mathbf{K},\mathbf{V})
=\operatorname{softmax}!\left(\frac{\mathbf{Q}\mathbf{K}^\top}{\sqrt{d_k}}\right)\mathbf{V}
$$

5.2 多头注意力
$$
\mathrm{MHA}(\mathbf{X})
=\mathrm{Concat}(\mathrm{head}_1,\dots,\mathrm{head}_h),\mathbf{W}_O
$$

5.3 位置编码（正余弦）
$$
\mathrm{PE}{(pos,2i)}=\sin!\left(\frac{pos}{10000^{2i/d{\text{model}}}}\right),\
\mathrm{PE}{(pos,2i+1)}=\cos!\left(\frac{pos}{10000^{2i/d{\text{model}}}}\right)
$$

5.4 RoPE（旋转位置编码，简式）
将 $(q_{2i},q_{2i+1})$ 与 $(k_{2i},k_{2i+1})$ 以角频率 $\theta_i$ 旋转：
$$
\begin{bmatrix}
q’{2i}\ q’{2i+1}
\end{bmatrix}

\begin{bmatrix}
\cos \theta_i & -\sin \theta_i\
\sin \theta_i & \cos \theta_i
\end{bmatrix}
\begin{bmatrix}
q_{2i}\ q_{2i+1}
\end{bmatrix}
\quad (\text{keys 同理})
$$

5.5 Transformer（Pre-Norm）Block
$$
\mathbf{y}=\mathbf{x}+\mathrm{Dropout}\big(\mathrm{MHA}(\mathrm{LN}(\mathbf{x}))\big),\quad
\mathbf{z}=\mathbf{y}+\mathrm{Dropout}\big(\mathrm{FFN}(\mathrm{LN}(\mathbf{y}))\big)
$$

⸻

6) RNN / LSTM / GRU（补充）

6.1 LSTM
$$
\begin{aligned}
\mathbf{i}_t&=\sigma(\mathbf{W}_i\mathbf{x}_t+\mathbf{U}i\mathbf{h}{t-1}+\mathbf{b}_i),\quad
\mathbf{f}_t=\sigma(\cdots),\quad
\mathbf{o}_t=\sigma(\cdots)\
\tilde{\mathbf{c}}_t&=\tanh(\mathbf{W}_c\mathbf{x}_t+\mathbf{U}c\mathbf{h}{t-1}+\mathbf{b}_c)\
\mathbf{c}_t&=\mathbf{f}t\odot \mathbf{c}{t-1}+\mathbf{i}_t\odot \tilde{\mathbf{c}}_t\
\mathbf{h}_t&=\mathbf{o}_t\odot \tanh(\mathbf{c}_t)
\end{aligned}
$$

6.2 GRU
$$
\begin{aligned}
\mathbf{z}_t&=\sigma(\mathbf{W}_z\mathbf{x}_t+\mathbf{U}z\mathbf{h}{t-1}),\quad
\mathbf{r}_t=\sigma(\mathbf{W}_r\mathbf{x}_t+\mathbf{U}r\mathbf{h}{t-1})\
\tilde{\mathbf{h}}_t&=\tanh(\mathbf{W}_h\mathbf{x}_t+\mathbf{U}_h(\mathbf{r}t\odot \mathbf{h}{t-1}))\
\mathbf{h}_t&=(1-\mathbf{z}t)\odot \mathbf{h}{t-1}+\mathbf{z}_t\odot \tilde{\mathbf{h}}_t
\end{aligned}
$$

⸻

7) 生成模型（补充）

7.1 VAE 重参数化与 ELBO
$$
\mathbf{z}=\boldsymbol{\mu}+\boldsymbol{\sigma}\odot\boldsymbol{\epsilon},\ \ \boldsymbol{\epsilon}\sim\mathcal{N}(\mathbf{0},\mathbf{I})
$$
$$
\mathcal{L}{\mathrm{ELBO}}
=\mathbb{E}{q_\phi(\mathbf{z}\mid\mathbf{x})}[\log p_\theta(\mathbf{x}\mid\mathbf{z})]
	•	D_{\mathrm{KL}}!\big(q_\phi(\mathbf{z}\mid\mathbf{x})\parallel p(\mathbf{z})\big)
$$

7.2 GAN / WGAN-GP
$$
\min_G \max_D\ \mathbb{E}{\mathbf{x}\sim p{\text{data}}}[\log D(\mathbf{x})]
+\mathbb{E}{\mathbf{z}\sim p(\mathbf{z})}[\log(1-D(G(\mathbf{z})))]
$$
$$
\min_G \max{D\in\mathcal{L}}
\ \mathbb{E}{\mathbf{x}\sim p{\text{data}}}[D(\mathbf{x})]
-\mathbb{E}{\mathbf{z}\sim p(\mathbf{z})}[D(G(\mathbf{z}))]
+\lambda ,\mathbb{E}{\hat{\mathbf{x}}}\big(|\nabla_{\hat{\mathbf{x}}}D(\hat{\mathbf{x}})|_2-1\big)^2
$$

7.3 扩散模型（简化常用表达）
前向噪声过程：
$$
q(\mathbf{x}t\mid \mathbf{x}{t-1})=\mathcal{N}!\big(\sqrt{1-\beta_t},\mathbf{x}_{t-1},,\beta_t\mathbf{I}\big)
$$
闭式：
$$
q(\mathbf{x}_t\mid \mathbf{x}_0)=\mathcal{N}!\big(\sqrt{\bar{\alpha}_t},\mathbf{x}_0,,(1-\bar{\alpha}t)\mathbf{I}\big),\ \ \bar{\alpha}t=\prod{s=1}^t(1-\beta_s)
$$
训练目标（噪声预测）：
$$
L=\mathbb{E}{t,\mathbf{x}0,\boldsymbol{\epsilon}}\ \big|\boldsymbol{\epsilon}-\boldsymbol{\epsilon}\theta(\sqrt{\bar{\alpha}_t}\mathbf{x}_0+\sqrt{1-\bar{\alpha}_t}\boldsymbol{\epsilon},t)\big|_2^2
$$

⸻

8) 信息论与判别界（补充）

8.1 熵 / 交叉熵 / KL
$$
H(p)=-\sum_x p(x)\log p(x),\quad
H(p,q)=-\sum_x p(x)\log q(x)
$$
$$
D_{\mathrm{KL}}(p\parallel q)=\sum_x p(x)\log\frac{p(x)}{q(x)}
$$

8.2 互信息
$$
I(X;Y)=D_{\mathrm{KL}}(p(x,y)\parallel p(x)p(y))
$$

⸻

9) 评估指标（补充）

9.1 分类
准确率：$ \text{Acc}=\tfrac{\mathrm{TP}+\mathrm{TN}}{\mathrm{TP}+\mathrm{FP}+\mathrm{TN}+\mathrm{FN}} $
精确率/召回率：$ \text{P}=\tfrac{\mathrm{TP}}{\mathrm{TP}+\mathrm{FP}},\ \text{R}=\tfrac{\mathrm{TP}}{\mathrm{TP}+\mathrm{FN}} $
F1：$ \text{F1}= \tfrac{2,\text{P},\text{R}}{\text{P}+\text{R}} $

9.2 分割（IoU / Dice）
$$
\mathrm{IoU}=\frac{|\text{Pred}\cap \text{GT}|}{|\text{Pred}\cup \text{GT}|},\quad
\mathrm{Dice}=\frac{2,|\text{Pred}\cap \text{GT}|}{|\text{Pred}|+|\text{GT}|}
$$

⸻

10) 数值稳定与技巧（补充）

10.1 Softmax 温度与 LogSumExp
$$
\operatorname{softmax}_i(\mathbf{z};T)=\frac{e^{z_i/T}}{\sum_j e^{z_j/T}},\quad
\log\sum_j e^{z_j}=\alpha+\log\sum_j e^{z_j-\alpha},\ \ \alpha=\max_j z_j
$$

10.2 GELU / Softplus
$$
\mathrm{GELU}(x)\approx \frac{1}{2}x\big(1+\tanh!\big(\sqrt{2/\pi}(x+0.044715x^3)\big)\big),
\quad \mathrm{Softplus}(x)=\log(1+e^{x})
$$

10.3 梯度裁剪（范数）
若 $|\mathbf{g}|_2>c$，则 $\ \mathbf{g}\leftarrow \mathbf{g}\cdot \dfrac{c}{|\mathbf{g}|_2}$

⸻

11) 反向传播与矩阵微分（补充）

链式法则（向量-雅可比）：
$$
\frac{\partial L}{\partial \mathbf{x}}
=\frac{\partial L}{\partial \mathbf{y}}\cdot \frac{\partial \mathbf{y}}{\partial \mathbf{x}}
$$
Jacobians / Hessian：
$$
\mathbf{J}_f=\frac{\partial f}{\partial \mathbf{x}}\in\mathbb{R}^{m\times n},\qquad
\mathbf{H}_f=\nabla^2 f(\mathbf{x})
$$
VJP（向量-雅可比积）：反向模式自动微分的核心。

⸻

12) 其他高频符号（补充）
	•	指示函数：$\mathbb{1}[\cdot]$；独立/条件独立：$X\perp!!!\perp Y,\ X\perp!!!\perp Y\mid Z$
	•	近似/成比例：$\approx,\ \propto$；极值自变量：$\arg\max,\ \arg\min$
	•	参数“帽/横/波浪”：估计 $\hat{\theta}$、均值 $\bar{x}$、近似 $\tilde{x}$
	•	数据划分：$\mathcal{D}{\text{train}},\ \mathcal{D}{\text{val}},\ \mathcal{D}_{\text{test}}$

⸻

使用建议
	•	优先记忆形状（batch/seq/feature）和数值稳定写法（logit 版 BCE、LogSumExp）。
	•	阅读论文时，先在草稿上统一作者的记号风格（如 $x$ 是否为列向量、是否预先做 LN）。
	•	对不熟悉的模块（如 RoPE/扩散），先掌握最小闭式公式再看实现细节。

—— 完 ——