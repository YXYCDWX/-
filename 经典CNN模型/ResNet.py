import torch
import torch.nn as nn

class BasicBlock(nn.Module):
    """
    ResNet 基础残差块
    
    Args:
        inplanes (int): 输入通道数
        planes (int): 输出通道数
        stride (int): 步长，默认为1
        downsample (nn.Module, optional): 下采样模块，默认为None
    """
    
    expansion: int = 1
    
    def __init__(self, inplanes: int, planes: int, stride: int = 1, downsample=None) -> None:
        """
        初始化基础残差块
        
        Args:
            inplanes (int): 输入通道数
            planes (int): 输出通道数
            stride (int): 步长，默认为1
            downsample (nn.Module, optional): 下采样模块，默认为None
        """
        super(BasicBlock, self).__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x (torch.Tensor): 输入张量
            
        Returns:
            torch.Tensor: 输出张量
        """
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = self.relu(out)

        return out

class Bottleneck(nn.Module):
    """
    ResNet 瓶颈残差块
    
    Args:
        inplanes (int): 输入通道数
        planes (int): 输出通道数
        stride (int): 步长，默认为1
        downsample (nn.Module, optional): 下采样模块，默认为None
    """
    
    expansion: int = 4
    
    def __init__(self, inplanes: int, planes: int, stride: int = 1, downsample=None) -> None:
        """
        初始化瓶颈残差块
        
        Args:
            inplanes (int): 输入通道数
            planes (int): 输出通道数
            stride (int): 步长，默认为1
            downsample (nn.Module, optional): 下采样模块，默认为None
        """
        super(Bottleneck, self).__init__()
        self.conv1 = nn.Conv2d(inplanes, planes, kernel_size=1, bias=False)
        self.bn1 = nn.BatchNorm2d(planes)
        self.conv2 = nn.Conv2d(planes, planes, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(planes)
        self.conv3 = nn.Conv2d(planes, planes * 4, kernel_size=1, bias=False)
        self.bn3 = nn.BatchNorm2d(planes * 4)
        self.relu = nn.ReLU(inplace=True)
        self.downsample = downsample
        self.stride = stride

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x (torch.Tensor): 输入张量
            
        Returns:
            torch.Tensor: 输出张量
        """
        identity = x

        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)
        out = self.relu(out)

        out = self.conv3(out)
        out = self.bn3(out)

        if self.downsample is not None:
            identity = self.downsample(x)

        out += identity
        out = self.relu(out)

        return out

class ResNet(nn.Module):
    """
    ResNet 基础模型类
    
    Args:
        block (nn.Module): 残差块类型
        layers (list): 各层残差块数量
        num_classes (int): 分类数量，默认为10
        zero_init_residual (bool): 是否零初始化残差块，默认为False
    """
    
    def __init__(self, block, layers: list, num_classes: int = 10, zero_init_residual: bool = False) -> None:
        """
        初始化ResNet模型
        
        Args:
            block (nn.Module): 残差块类型
            layers (list): 各层残差块数量
            num_classes (int): 分类数量，默认为10
            zero_init_residual (bool): 是否零初始化残差块，默认为False
        """
        super(ResNet, self).__init__()
        self.inplanes = 64
        self.conv1 = nn.Conv2d(1, 64, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        self.layer1 = self._make_layer(block, 64, layers[0])
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2)
        self.layer3 = self._make_layer(block, 256, layers[2], stride=2)
        self.layer4 = self._make_layer(block, 512, layers[3], stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(512 * block.expansion, num_classes)

        # 权重初始化
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

        # 零初始化残差块
        if zero_init_residual:
            for m in self.modules():
                if isinstance(m, Bottleneck):
                    nn.init.constant_(m.bn3.weight, 0)
                elif isinstance(m, BasicBlock):
                    nn.init.constant_(m.bn2.weight, 0)

    def _make_layer(self, block, planes: int, blocks: int, stride: int = 1) -> nn.Sequential:
        """
        创建ResNet层
        
        Args:
            block (nn.Module): 残差块类型
            planes (int): 输出通道数
            blocks (int): 残差块数量
            stride (int): 步长，默认为1
            
        Returns:
            nn.Sequential: ResNet层
        """
        downsample = None
        if stride != 1 or self.inplanes != planes * block.expansion:
            downsample = nn.Sequential(
                nn.Conv2d(self.inplanes, planes * block.expansion, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(planes * block.expansion),
            )

        layers = []
        layers.append(block(self.inplanes, planes, stride, downsample))
        self.inplanes = planes * block.expansion
        for _ in range(1, blocks):
            layers.append(block(self.inplanes, planes))

        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x (torch.Tensor): 输入张量，形状为 (batch_size, 1, height, width)
            
        Returns:
            torch.Tensor: 输出张量，形状为 (batch_size, num_classes)
        """
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)

        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        x = self.fc(x)

        return x

class ResNet18(ResNet):
    """
    ResNet-18 模型
    """
    def __init__(self, num_classes: int = 10) -> None:
        super(ResNet18, self).__init__(BasicBlock, [2, 2, 2, 2], num_classes)

class ResNet34(ResNet):
    """
    ResNet-34 模型
    """
    def __init__(self, num_classes: int = 10) -> None:
        super(ResNet34, self).__init__(BasicBlock, [3, 4, 6, 3], num_classes)

class ResNet50(ResNet):
    """
    ResNet-50 模型
    """
    def __init__(self, num_classes: int = 10) -> None:
        super(ResNet50, self).__init__(Bottleneck, [3, 4, 6, 3], num_classes)
