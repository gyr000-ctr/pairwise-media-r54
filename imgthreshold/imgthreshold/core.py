"""imgthreshold 核心 API（初始未实现，仅标准库）。"""


class Threshold:
    def otsu(self, image):
        """单阈值"""
        raise NotImplementedError

    def multi(self, image, levels):
        """多阈值"""
        raise NotImplementedError

    def between_class(self, hist, t):
        """类间方差"""
        raise NotImplementedError
