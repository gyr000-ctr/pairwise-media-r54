"""imgnlm 核心 API（初始未实现，仅标准库）。"""


class Nlm:
    def __init__(self, patch, search, h):
        """构造"""
        raise NotImplementedError

    def weights(self, image, x, y):
        """权重"""
        raise NotImplementedError

    def apply(self, image):
        """去噪"""
        raise NotImplementedError
