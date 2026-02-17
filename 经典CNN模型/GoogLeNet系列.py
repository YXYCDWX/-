import torch
import torch.nn as nn
import torch.nn.functional as F

#-------------------------------------------内置类--------------------------------------------
class Inception(nn.Module):
    """
    Inception模块
    
    Args:
        in_channels (int): 输入通道数
        ch1x1 (int): 1x1卷积输出通道数
        ch3x3red (int): 3x3卷积降维输出通道数
        ch3x3 (int): 3x3卷积输出通道数
        ch5x5red (int): 5x5卷积降维输出通道数
        ch5x5 (int): 5x5卷积输出通道数
        pool_proj (int): 池化后1x1卷积输出通道数
    """
    
    def __init__(self, in_channels: int, ch1x1: int, ch3x3red: int, ch3x3: int, ch5x5red: int, ch5x5: int, pool_proj: int) -> None:
        """
        初始化Inception模块
        
        Args:
            in_channels (int): 输入通道数
            ch1x1 (int): 1x1卷积输出通道数
            ch3x3red (int): 3x3卷积降维输出通道数
            ch3x3 (int): 3x3卷积输出通道数
            ch5x5red (int): 5x5卷积降维输出通道数
            ch5x5 (int): 5x5卷积输出通道数
            pool_proj (int): 池化后1x1卷积输出通道数
        """
        super(Inception, self).__init__()

        self.branch1 = BasicConv2d(in_channels, ch1x1, kernel_size=1)

        self.branch2 = nn.Sequential(
            BasicConv2d(in_channels, ch3x3red, kernel_size=1),
            BasicConv2d(ch3x3red, ch3x3, kernel_size=3, padding=1)
        )

        self.branch3 = nn.Sequential(
            BasicConv2d(in_channels, ch5x5red, kernel_size=1),
            BasicConv2d(ch5x5red, ch5x5, kernel_size=5, padding=2)
        )

        self.branch4 = nn.Sequential(
            nn.MaxPool2d(kernel_size=3, stride=1, padding=1),
            BasicConv2d(in_channels, pool_proj, kernel_size=1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x (torch.Tensor): 输入张量
            
        Returns:
            torch.Tensor: 输出张量
        """
        branch1 = self.branch1(x)
        branch2 = self.branch2(x)
        branch3 = self.branch3(x)
        branch4 = self.branch4(x)

        outputs = [branch1, branch2, branch3, branch4]
        return torch.cat(outputs, 1)

class Inception3(nn.Module):
    """
    InceptionV3模块
    
    Args:
        in_channels (int): 输入通道数
        ch1x1 (int): 1x1卷积输出通道数
        ch3x3red (int): 3x3卷积降维输出通道数
        ch3x3 (int): 3x3卷积输出通道数
        ch5x5red (int): 5x5卷积降维输出通道数
        ch5x5 (int): 5x5卷积输出通道数
        pool_proj (int): 池化后1x1卷积输出通道数
    """
    
    def __init__(self, in_channels: int, ch1x1: int, ch3x3red: int, ch3x3: int, ch5x5red: int, ch5x5: int, pool_proj: int) -> None:
        """
        初始化InceptionV3模块
        
        Args:
            in_channels (int): 输入通道数
            ch1x1 (int): 1x1卷积输出通道数
            ch3x3red (int): 3x3卷积降维输出通道数
            ch3x3 (int): 3x3卷积输出通道数
            ch5x5red (int): 5x5卷积降维输出通道数
            ch5x5 (int): 5x5卷积输出通道数
            pool_proj (int): 池化后1x1卷积输出通道数
        """
        super(Inception3, self).__init__()
        self.branch1 = BasicConv2d(in_channels, ch1x1, kernel_size=1)

        self.branch2 = nn.Sequential(
            BasicConv2d(in_channels, ch3x3red, kernel_size=1),
            BasicConv2d(ch3x3red, ch3x3, kernel_size=3, padding=1)
        )

        self.branch3 = nn.Sequential(
            BasicConv2d(in_channels, ch5x5red, kernel_size=1),
            BasicConv2d(ch5x5red, ch5x5, kernel_size=5, padding=2)
        )

        self.branch4 = nn.Sequential(
            nn.MaxPool2d(kernel_size=3, stride=1, padding=1),
            BasicConv2d(in_channels, pool_proj, kernel_size=1)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x (torch.Tensor): 输入张量
            
        Returns:
            torch.Tensor: 输出张量
        """
        branch1 = self.branch1(x)
        branch2 = self.branch2(x)
        branch3 = self.branch3(x)
        branch4 = self.branch4(x)

        outputs = [branch1, branch2, branch3, branch4]
        return torch.cat(outputs, 1)

class InceptionAux(nn.Module):
    """
    Inception辅助分类器
    
    Args:
        in_channels (int): 输入通道数
        num_classes (int): 分类数量
    """
    
    def __init__(self, in_channels: int, num_classes: int) -> None:
        """
        初始化Inception辅助分类器
        
        Args:
            in_channels (int): 输入通道数
            num_classes (int): 分类数量
        """
        super(InceptionAux, self).__init__()
        self.conv = BasicConv2d(in_channels, 128, kernel_size=1)
        self.fc1 = nn.Linear(2048, 1024)
        self.fc2 = nn.Linear(1024, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x (torch.Tensor): 输入张量
            
        Returns:
            torch.Tensor: 输出张量
        """
        x = F.adaptive_avg_pool2d(x, (4, 4))
        x = self.conv(x)
        x = x.view(x.size(0), -1)
        x = F.relu(self.fc1(x), inplace=True)
        x = F.dropout(x, 0.7, training=self.training)
        x = self.fc2(x)
        return x

class BasicConv2d(nn.Module):
    """
    基础卷积模块
    
    Args:
        in_channels (int): 输入通道数
        out_channels (int): 输出通道数
        **kwargs: 其他卷积参数
    """
    
    def __init__(self, in_channels: int, out_channels: int, **kwargs) -> None:
        """
        初始化基础卷积模块
        
        Args:
            in_channels (int): 输入通道数
            out_channels (int): 输出通道数
            **kwargs: 其他卷积参数
        """
        super(BasicConv2d, self).__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, bias=False, **kwargs)
        self.bn = nn.BatchNorm2d(out_channels, eps=0.001)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x (torch.Tensor): 输入张量
            
        Returns:
            torch.Tensor: 输出张量
        """
        x = self.conv(x)
        x = self.bn(x)
        return F.relu(x, inplace=True)

#-------------------------------------------模型--------------------------------------------

class InceptionV1(nn.Module):
    """
    InceptionV1 (GoogLeNet) 模型
    
    Args:
        num_classes (int): 分类数量，默认为10
        aux_logits (bool): 是否使用辅助分类器，默认为True
        init_weights (bool): 是否初始化权重，默认为True
    """
    
    def __init__(self, num_classes: int = 10, aux_logits: bool = True, init_weights: bool = True) -> None:
        """
        初始化InceptionV1模型
        
        Args:
            num_classes (int): 分类数量，默认为10
            aux_logits (bool): 是否使用辅助分类器，默认为True
            init_weights (bool): 是否初始化权重，默认为True
        """
        super(InceptionV1, self).__init__()
        self.aux_logits = aux_logits

        self.conv1 = BasicConv2d(1, 64, kernel_size=7, stride=2, padding=3)
        self.maxpool1 = nn.MaxPool2d(3, stride=2, ceil_mode=True)
        self.conv2 = BasicConv2d(64, 64, kernel_size=1)
        self.conv3 = BasicConv2d(64, 192, kernel_size=3, padding=1)
        self.maxpool2 = nn.MaxPool2d(3, stride=2, ceil_mode=True)

        self.inception3a = Inception(192, 64, 96, 128, 16, 32, 32)
        self.inception3b = Inception(256, 128, 128, 192, 32, 96, 64)
        self.maxpool3 = nn.MaxPool2d(3, stride=2, ceil_mode=True)

        self.inception4a = Inception(480, 192, 96, 208, 16, 48, 64)
        self.inception4b = Inception(512, 160, 112, 224, 24, 64, 64)
        self.inception4c = Inception(512, 128, 128, 256, 24, 64, 64)
        self.inception4d = Inception(512, 112, 144, 288, 32, 64, 64)
        self.inception4e = Inception(528, 256, 160, 320, 32, 128, 128)
        self.maxpool4 = nn.MaxPool2d(2, stride=2, ceil_mode=True)

        self.inception5a = Inception(832, 256, 160, 320, 32, 128, 128)
        self.inception5b = Inception(832, 384, 192, 384, 48, 128, 128)

        if self.aux_logits:
            self.aux1 = InceptionAux(512, num_classes)
            self.aux2 = InceptionAux(528, num_classes)

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.dropout = nn.Dropout(0.4)
        self.fc = nn.Linear(1024, num_classes)

        if init_weights:
            self._initialize_weights()

    def forward(self, x: torch.Tensor) -> torch.Tensor or tuple:
        """
        前向传播
        
        Args:
            x (torch.Tensor): 输入张量，形状为 (batch_size, 1, height, width)
            
        Returns:
            torch.Tensor or tuple: 训练时返回 (主分类器输出, 辅助分类器1输出, 辅助分类器2输出)
                                  测试时返回主分类器输出
        """
        x = self.conv1(x)
        x = self.maxpool1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = self.maxpool2(x)

        x = self.inception3a(x)
        x = self.inception3b(x)
        x = self.maxpool3(x)

        x = self.inception4a(x)
        if self.training and self.aux_logits:
            aux1 = self.aux1(x)

        x = self.inception4b(x)
        x = self.inception4c(x)
        x = self.inception4d(x)
        if self.training and self.aux_logits:
            aux2 = self.aux2(x)

        x = self.inception4e(x)
        x = self.maxpool4(x)

        x = self.inception5a(x)
        x = self.inception5b(x)

        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        x = self.dropout(x)
        x = self.fc(x)

        if self.training and self.aux_logits:
            return x, aux1, aux2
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


class InceptionV3(nn.Module):
    """
    InceptionV3 模型
    
    Args:
        num_classes (int): 分类数量，默认为10
    """
    
    def __init__(self, num_classes: int = 10) -> None:
        """
        初始化InceptionV3模型
        
        Args:
            num_classes (int): 分类数量，默认为10
        """
        super(InceptionV3, self).__init__()
        # 简化版本的InceptionV3，适用于MNIST数据集
        self.features = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, stride=2, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
            nn.Conv2d(64, 80, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(80, 192, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
        )

        # Inception模块
        self.inception3a = Inception3(192, 64, 96, 128, 16, 32, 32)
        self.inception3b = Inception3(256, 128, 128, 192, 32, 96, 64)
        self.maxpool3 = nn.MaxPool2d(3, stride=2, padding=1)

        self.inception4a = Inception3(480, 192, 96, 208, 16, 48, 64)
        self.inception4b = Inception3(512, 160, 112, 224, 24, 64, 64)
        self.inception4c = Inception3(512, 128, 128, 256, 24, 64, 64)
        self.inception4d = Inception3(512, 112, 144, 288, 32, 64, 64)
        self.inception4e = Inception3(528, 256, 160, 320, 32, 128, 128)
        self.maxpool4 = nn.MaxPool2d(2, stride=2)

        self.inception5a = Inception3(832, 256, 160, 320, 32, 128, 128)
        self.inception5b = Inception3(832, 384, 192, 384, 48, 128, 128)

        # 分类器
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.dropout = nn.Dropout(0.5)
        self.fc = nn.Linear(1024, num_classes)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播
        
        Args:
            x (torch.Tensor): 输入张量，形状为 (batch_size, 1, height, width)
            
        Returns:
            torch.Tensor: 输出张量，形状为 (batch_size, num_classes)
        """
        x = self.features(x)
        x = self.inception3a(x)
        x = self.inception3b(x)
        x = self.maxpool3(x)
        x = self.inception4a(x)
        x = self.inception4b(x)
        x = self.inception4c(x)
        x = self.inception4d(x)
        x = self.inception4e(x)
        x = self.maxpool4(x)
        x = self.inception5a(x)
        x = self.inception5b(x)
        x = self.avgpool(x)
        x = x.view(x.size(0), -1)
        x = self.dropout(x)
        x = self.fc(x)
        return x
