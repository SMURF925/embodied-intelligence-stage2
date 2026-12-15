# Day 2.5：PyTorch 张量操作预备课

> 当前先做这一课，再继续 Day 3。预计 90～120 分钟，可以拆成两次。
>
> 今天不是背 API，而是把“看 shape 选择操作”练熟一点。

## 1. 文件入口

完整示例和小练习：

```text
stage2_5/labs/day02_5_tensor_api.py
```

自动检查：

```bash
python -m pytest stage2_5/tests/test_day02_5_tensor_api.py -q
```

实验记录：

```text
stage2_5/review/Day02_5_API练习记录.md
```

## 2. 先运行完整示例

```bash
python -m stage2_5.labs.day02_5_tensor_api
```

文件前半部分的 `demo_*` 已经写完整。先不要背代码，只看打印结果，并回答：

```text
cat 是在哪个已有维度上接长？
stack 为什么会多一个维度？
reshape 改变元素数量了吗？
permute 改变元素值了吗？
[None, None, :, :] 为什么能增加两个长度为 1 的轴？
```

## 3. 五组最小实验

### A. `cat`：沿已有轴拼接

```python
a = torch.tensor([[1, 2], [3, 4]])   # [2,2]
b = torch.tensor([[5], [6]])         # [2,1]
c = torch.cat([a, b], dim=1)         # [2,3]
```

`dim=1` 表示列这一维变长。其他维度必须相同。

单变量实验：改成 `dim=0`，先预测为什么会报错。

### B. `stack`：增加一个新轴

```python
a = torch.tensor([1, 2, 3])
b = torch.tensor([4, 5, 6])
c = torch.stack([a, b], dim=0)       # [2,3]
```

`cat` 要沿已有轴连接；`stack` 会建立一个新轴。

### C. `reshape`：重新解释同一批元素

```python
x = torch.arange(24)                 # [24]
y = x.reshape(2, 3, 4)               # [2,3,4]
```

元素总数必须保持 24。

### D. `permute`：改变轴顺序

```python
x = torch.randn(2, 5, 3, 4)          # [B,N,H,D]
y = x.permute(0, 2, 1, 3)            # [B,H,N,D]
```

这里是把 token 轴 `N` 和 head 轴 `H` 交换位置。

### E. 广播：长度为 1 的轴可以自动扩展

```python
x = torch.randn(2, 3, 5, 4)          # [B,H,N,D]
table = torch.randn(5, 4)             # [N,D]
table = table[None, None, :, :]       # [1,1,N,D]
y = x * table                         # [B,H,N,D]
```

`table` 没有真的复制成很多份；运算时按 batch 和 head 自动广播。

## 4. 再做四个小练习

主文件后半部分只有四个短练习：

1. 用切片拆出偶数位和奇数位特征；
2. 用 `stack + flatten` 把特征对重新交错；
3. 用 `cat` 把新 KV 追加到旧 cache；
4. 用绝对位置和广播生成 cached causal mask。

每题先写输入/输出 shape，再写代码。卡住时按 [带练学习法](../Stage2.5_带练学习法与API地图.md) 使用 H1、H2、H3。

## 5. 验收

- [ ] 能用自己的话区分 `cat` 和 `stack`。
- [ ] 能解释 `[B,N,H,D] -> [B,H,N,D]` 为什么用 `permute`。
- [ ] 能解释 `[N,D] -> [1,1,N,D]` 的目的。
- [ ] 自动测试通过 `7 / 7`。
- [ ] 第二天不看完整答案重写 `append_kv_cache`。

完成后，再回到 Day 3。届时遇到 `stack`、`flatten`、`cat` 和广播就不再是第一次见。
