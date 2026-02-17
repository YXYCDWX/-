import torch
import torch.nn as nn

class VGG(nn.Module):
    """
    VGG 基础模型类
    
    Args:
        features (nn.Sequential): 特征提取层
        num_classes (int): 分类数量，默认为10
        init_weights (bool): 是否初始化权重，默认为True
    """
    
    def __init__(self, features: nn.Sequential, num_classes: int = 10, init_weights: bool = True) -> None:
        """
        初始化VGG模型
        
        Args:
            features (nn.Sequential): 特征提取层
            num_classes (int): 分类数量，默认为10
            init_weights (bool): 是否初始化权重，默认为True
        """
        super(VGG, self).__init__()
        self.features = features
        self.avgpool = nn.AdaptiveAvgPool2d((7, 7))
        # 简化全连接层：从3层减少到2层，大幅减少参数
        self.classifier = nn.Sequential(
            nn.Linear(512 * 7 * 7, 512),  # 从4096降低到512
            nn.ReLU(inplace=True),  # 使用inplace=True节省内存
            nn.Dropout(p=0.5),  # 明确指定dropout概率
            nn.Linear(512, num_classes),  # 直接连接到输出
        )
        if init_weights:
            self._initialize_weights()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x (torch.Tensor): 输入张量，形状为 (batch_size, 1, height, width)
            
        Returns:
            torch.Tensor: 输出张量，形状为 (batch_size, num_classes)
        """
        x = self.features(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x

    def _initialize_weights(self) -> None:
        """
        初始化权重
        """
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)

def maker(arch_config: list, batch_norm: bool = False) -> nn.Sequential:
    """
    创建VGG特征提取层
    
    Args:
        arch_config (list): 网络架构配置
        batch_norm (bool): 是否使用批量归一化，默认为False
        
    Returns:
        nn.Sequential: 特征提取层
    """
    layers = []
    in_channels = 1
    for v in arch_config:
        if v == 'Max':
            layers += [nn.MaxPool2d(kernel_size=2, stride=2)]
        else:
            conv2d = nn.Conv2d(in_channels, v, kernel_size=3, padding=1)
            if batch_norm:
                layers += [conv2d, nn.BatchNorm2d(v), nn.ReLU(inplace=True)]
            else:
                layers += [conv2d, nn.ReLU(inplace=True)]
            in_channels = v
    return nn.Sequential(*layers)

# VGG网络配置
VGG_ARCHS = {
    'VGG11': [64, 'Max', 128, 'Max', 256, 256, 'Max', 512, 512, 'Max', 512, 512, 'Max'],
    'VGG13': [64, 64, 'Max', 128, 128, 'Max', 256, 256, 'Max', 512, 512, 'Max', 512, 512, 'Max'],
    'VGG16': [64, 64, 'Max', 128, 128, 'Max', 256, 256, 256, 'Max', 512, 512, 512, 'Max', 512, 512, 512, 'Max'],
    'VGG19': [64, 64, 'Max', 128, 128, 'Max', 256, 256, 256, 256, 'Max', 512, 512, 512, 512, 'Max', 512, 512, 512, 512, 'Max'],
}

class VGG11(VGG):
    """
    VGG11 模型
    """
    def __init__(self, num_classes: int = 10, init_weights: bool = True) -> None:
        super(VGG11, self).__init__(maker(VGG_ARCHS['VGG11']), num_classes, init_weights)

class VGG13(VGG):
    """
    VGG13 模型
    """
    def __init__(self, num_classes: int = 10, init_weights: bool = True) -> None:
        super(VGG13, self).__init__(maker(VGG_ARCHS['VGG13']), num_classes, init_weights)

class VGG16(VGG):
    """
    VGG16 模型
    """
    def __init__(self, num_classes: int = 10, init_weights: bool = True) -> None:
        super(VGG16, self).__init__(maker(VGG_ARCHS['VGG16']), num_classes, init_weights)

class VGG19(VGG):
    """
    VGG19 模型
    """
    def __init__(self, num_classes: int = 10, init_weights: bool = True) -> None:
        super(VGG19, self).__init__(maker(VGG_ARCHS['VGG19']), num_classes, init_weights)

class VGG11_BN(VGG):
    """
    VGG11 带批量归一化模型
    """
    def __init__(self, num_classes: int = 10, init_weights: bool = True) -> None:
        super(VGG11_BN, self).__init__(maker(VGG_ARCHS['VGG11'], batch_norm=True), num_classes, init_weights)

class VGG13_BN(VGG):
    """
    VGG13 带批量归一化模型
    """
    def __init__(self, num_classes: int = 10, init_weights: bool = True) -> None:
        super(VGG13_BN, self).__init__(maker(VGG_ARCHS['VGG13'], batch_norm=True), num_classes, init_weights)

class VGG16_BN(VGG):
    """
    VGG16 带批量归一化模型
    """
    def __init__(self, num_classes: int = 10, init_weights: bool = True) -> None:
        super(VGG16_BN, self).__init__(maker(VGG_ARCHS['VGG16'], batch_norm=True), num_classes, init_weights)

class VGG19_BN(VGG):
    """
    VGG19 带批量归一化模型
    """
    def __init__(self, num_classes: int = 10, init_weights: bool = True) -> None:
        super(VGG19_BN, self).__init__(maker(VGG_ARCHS['VGG19'], batch_norm=True), num_classes, init_weights)
