# imgthreshold

## 题面（可直接粘贴）

多级 Otsu（动态规划）。约束：k 级阈值必须用类间方差的一维 DP 求解（复杂度 O(L^2·k)），与暴力枚举全部组合的结果一致（≤1e-9）；阈值严格递增且落在 [0,1]；类间方差用累积和计算（不得重复求和）；单峰退化直方图返回单阈值并标记；100 万像素不超过 700 ms；非法级数可区分报错。 工作目录为仓库内的 imgthreshold/。 验收：cd imgthreshold && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd imgthreshold && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：图像处理
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
