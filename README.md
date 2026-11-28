# pairwise-cloudgame-input-decode

## 领域

游戏、图形与多媒体

## 主题

云游戏串流输入重排与解码队列

## 说明

输入序列重排、参考帧保护、surface 生命周期。

初始状态下 `av/cloudgame.py` 中所有函数抛出 `NotImplementedError`，测试全部失败。
修复实现后运行：

```bash
python -m pytest -q
```

期望全部通过。
