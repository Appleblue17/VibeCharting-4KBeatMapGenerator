1. Introduction

第一段讲背景，所以应该讲“为什么要做这件事”，difficulty 在第三段才讲。我已经简单写了一些，但是表意可能不够精准，请你顺着这个意思改一下措辞和语句

第二段讲的是 musical grid 亮点，但是跟第四段重复了，删掉

第四段把两个点混到一起了。一共三个亮点，分开来一个一段

2. Related Work

还需要再压缩。第二段 Timing representations 从正文里删掉，移动到附录里

3. Model

Figure 1: audio 进 encoder 的 convolution 没有体现；encoder 和 decoder 最好也明确标一下

4. Training

再缩，只保留 stage 1 和 stage 2 的简要解释：这两个 stage 分别做了什么，以及 loss 公式和 corpus size并合到一段。其他部分全部放到附录

另外，这里说”The corpus is 1,854 charts with cached mel spectrograms and 1,500 MSD-labelled charts.“，但其实 v5 初始系数是 warm start,从 v4 已经经过大量训练的模型过来的，所以可能应当将 v4 理解为 pretraining，而 v5 类似 finetune 之类的