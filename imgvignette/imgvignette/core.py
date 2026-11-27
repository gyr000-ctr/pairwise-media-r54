"""imgvignette 核心 API（初始未实现，仅标准库）。"""


class Vignette:
    def __init__(self, strength, radius, softness):
        """构造"""
        raise NotImplementedError

    def factor(self, x, y):
        """衰减因子"""
        raise NotImplementedError

    def apply(self, image):
        """应用"""
        raise NotImplementedError
