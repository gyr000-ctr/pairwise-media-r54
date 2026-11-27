"""imglut3d 核心 API（初始未实现，仅标准库）。"""


class Lut3D:
    def __init__(self, size, table):
        """构造"""
        raise NotImplementedError

    def weights(self, rgb):
        """权重"""
        raise NotImplementedError

    def apply(self, rgb):
        """查表"""
        raise NotImplementedError
