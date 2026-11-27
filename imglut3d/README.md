# imglut3d

## 题面（可直接粘贴）

3D LUT 插值与反查。约束：三线性与四面体两种插值都要实现，且二者差 ≤1 个量化步；三线性权重和为 1（≤1e-12）；必须实现由输出反查输入的牛顿迭代，往返 ≤1e-6；恒等 LUT 时输出不变（≤1e-12）；边界 clamp；10 万次不超过 500 ms；非法 LUT 尺寸可区分报错。 工作目录为仓库内的 imglut3d/。 验收：cd imglut3d && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd imglut3d && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：图像处理
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
