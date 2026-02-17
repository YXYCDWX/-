import torch
import torch.nn as nn
import torch.nn.functional as F

class DenseNet(nn.Module):
    """
    DenseNet 基础模型类
    
    Args:
        growth_rate (int): 增长率，默认为32
        block_config (tuple): 各层密集块配置，默认为(6, 12, 24, 16)
        num_init_features (int): 初始特征数量，默认为64
        bn_size (int): 批量归一化大小，默认为4
        drop_rate (float):  dropout率，默认为0
        num_classes (int): 分类数量，默认为10
    """
    
    def __init__(self, growth_rate: int = 32, block_config: tuple = (6, 12, 24, 16),
                 num_init_features: int = 64, bn_size: int = 4, drop_rate: float = 0,
                 num_classes: int = 10) -> None:
        """
        初始化DenseNet模型
        
        Args:
            growth_rate (int): 增长率，默认为32
            block_config (tuple): 各层密集块配置，默认为(6, 12, 24, 16)
            num_init_features (int): 初始特征数量，默认为64
            bn_size (int): 批量归一化大小，默认为4
            drop_rate (float):  dropout率，默认为0
            num_classes (int): 分类数量，默认为10
        """
        super(DenseNet, self).__init__()

        # 初始卷积层
        self.features = nn.Sequential(
            nn.Conv2d(1, num_init_features, kernel_size=7, stride=2, padding=3, bias=False),
            nn.BatchNorm2d(num_init_features),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        )

        # 密集块
        num_features = num_init_features
        for i, num_layers in enumerate(block_config):
            block = _DenseBlock(num_layers=num_layers, num_input_features=num_features,
                                bn_size=bn_size, growth_rate=growth_rate, drop_rate=drop_rate)
            self.features.add_module('denseblock%d' % (i + 1), block)
            num_features = num_features + num_layers * growth_rate
            if i != len(block_config) - 1:
                trans = _Transition(num_input_features=num_features, num_output_features=num_features // 2)
                self.features.add_module('transition%d' % (i + 1), trans)
                num_features = num_features // 2

        # 最终批处理归一化
        self.features.add_module('norm5', nn.BatchNorm2d(num_features))

        # 分类器
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(num_features, num_classes)
        )

        # 权重初始化
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.constant_(m.bias, 0)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x (torch.Tensor): 输入张量，形状为 (batch_size, 1, height, width)
            
        Returns:
            torch.Tensor: 输出张量，形状为 (batch_size, num_classes)
        """
        features = self.features(x)
        out = F.relu(features, inplace=True)
        out = self.classifier(out)
        return out


class _DenseLayer(nn.Module):
    """
    密集层
    
    Args:
        num_input_features (int): 输入特征数量
        growth_rate (int): 增长率
        bn_size (int): 批量归一化大小
        drop_rate (float): dropout率
    """
    
    def __init__(self, num_input_features: int, growth_rate: int, bn_size: int, drop_rate: float) -> None:
        """
        初始化密集层
        
        Args:
            num_input_features (int): 输入特征数量
            growth_rate (int): 增长率
            bn_size (int): 批量归一化大小
            drop_rate (float): dropout率
        """
        super(_DenseLayer, self).__init__()
        self.norm1 = nn.BatchNorm2d(num_input_features)
        self.relu1 = nn.ReLU(inplace=True)
        self.conv1 = nn.Conv2d(num_input_features, bn_size * growth_rate, kernel_size=1, stride=1, bias=False)

        self.norm2 = nn.BatchNorm2d(bn_size * growth_rate)
        self.relu2 = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(bn_size * growth_rate, growth_rate, kernel_size=3, stride=1, padding=1, bias=False)

        self.drop_rate = drop_rate

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x (torch.Tensor): 输入张量
            
        Returns:
            torch.Tensor: 输出张量
        """
        out = self.conv1(self.relu1(self.norm1(x)))
        out = self.conv2(self.relu2(self.norm2(out)))
        if self.drop_rate > 0:
            out = F.dropout(out, p=self.drop_rate, training=self.training)
        return torch.cat([x, out], 1)


class _DenseBlock(nn.Module):
    """
    密集块
    
    Args:
        num_layers (int): 层数
        num_input_features (int): 输入特征数量
        bn_size (int): 批量归一化大小
        growth_rate (int): 增长率
        drop_rate (float): dropout率
    """
    
    def __init__(self, num_layers: int, num_input_features: int, bn_size: int, growth_rate: int, drop_rate: float) -> None:
        """
        初始化密集块
        
        Args:
            num_layers (int): 层数
            num_input_features (int): 输入特征数量
            bn_size (int): 批量归一化大小
            growth_rate (int): 增长率
            drop_rate (float): dropout率
        """
        super(_DenseBlock, self).__init__()
        for i in range(num_layers):
            layer = _DenseLayer(num_input_features + i * growth_rate, growth_rate, bn_size, drop_rate)
            self.add_module('denselayer%d' % (i + 1), layer)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x (torch.Tensor): 输入张量
            
        Returns:
            torch.Tensor: 输出张量
        """
        for layer in self.children():
            x = layer(x)
        return x


class _Transition(nn.Module):
    """
    过渡层
    
    Args:
        num_input_features (int): 输入特征数量
        num_output_features (int): 输出特征数量
    """
    
    def __init__(self, num_input_features: int, num_output_features: int) -> None:
        """
        初始化过渡层
        
        Args:
            num_input_features (int): 输入特征数量
            num_output_features (int): 输出特征数量
        """
        super(_Transition, self).__init__()
        self.norm = nn.BatchNorm2d(num_input_features)
        self.relu = nn.ReLU(inplace=True)
        self.conv = nn.Conv2d(num_input_features, num_output_features, kernel_size=1, stride=1, bias=False)
        self.pool = nn.AvgPool2d(kernel_size=2, stride=2)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x (torch.Tensor): 输入张量
            
        Returns:
            torch.Tensor: 输出张量
        """
        out = self.conv(self.relu(self.norm(x)))
        out = self.pool(out)
        return out


class DenseNet121(DenseNet):
    """
    DenseNet-121 模型
    
    Args:
        num_classes (int): 分类数量，默认为10
    """
    
    def __init__(self, num_classes: int = 10) -> None:
        """
        初始化DenseNet-121模型
        
        Args:
            num_classes (int): 分类数量，默认为10
        """
        super(DenseNet121, self).__init__(growth_rate=32, block_config=(6, 12, 24, 16), num_classes=num_classes)


class DenseNet169(DenseNet):
    """
    DenseNet-169 模型
    
    Args:
        num_classes (int): 分类数量，默认为10
    """
    
    def __init__(self, num_classes: int = 10) -> None:
        """
        初始化DenseNet-169模型
        
        Args:
            num_classes (int): 分类数量，默认为10
        """
        super(DenseNet169, self).__init__(growth_rate=32, block_config=(6, 12, 32, 32), num_classes=num_classes)
