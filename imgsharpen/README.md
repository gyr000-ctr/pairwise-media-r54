# imgsharpen

## 题面（可直接粘贴）

拉普拉斯锐化与过冲抑制。约束：拉普拉斯核与解析式一致（≤1e-12）；锐化后过冲不超过超调上限（可测）；强度 0 恒等（≤1e-12）；常量图不变；零交叉位置不移动（≤1e-6）；100 万像素不超过 500 ms；非法强度可区分报错。 工作目录为仓库内的 imgsharpen/。 验收：cd imgsharpen && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd imgsharpen && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：图像处理
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
