"""imgsharpen 核心 API（初始未实现，仅标准库）。"""


class Sharpen:
    def kernel(self):
        """拉普拉斯核"""
        raise NotImplementedError

    def apply(self, image, amount):
        """锐化"""
        raise NotImplementedError

    def overshoot(self, image):
        """最大过冲"""
        raise NotImplementedError
