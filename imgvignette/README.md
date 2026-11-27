# imgvignette

## 题面（可直接粘贴）

物理暗角（cos^4）与解析积分。约束：衰减必须按 cos^4 物理式给出，并与多项式拟合对照 ≤1e-6；中心为 1（≤1e-12）、单调递减；必须支持椭圆与圆角矩形画幅，且整图衰减因子的面积均值与解析积分差 ≤1%；强度 0 恒等；100 万像素不超过 600 ms；非法强度与非法画幅可区分报错。 工作目录为仓库内的 imgvignette/。 验收：cd imgvignette && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd imgvignette && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：图像处理
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
