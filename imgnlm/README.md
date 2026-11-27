# imgnlm

## 题面（可直接粘贴）

非局部均值去噪。约束：权重按块相似度指数衰减且权重和为 1（≤1e-12）；搜索窗与块尺寸可配；常量图不变（≤1e-12）；去噪后方差下降且阶跃边保持 ≥50%；100 万像素不超过 900 ms；非法块尺寸与非法 h 可区分报错。 工作目录为仓库内的 imgnlm/。 验收：cd imgnlm && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd imgnlm && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：图像处理
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
