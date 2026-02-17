import torch
import torch.nn as nn

class AlexNet(nn.Module):
    """
    AlexNet 模型实现
    
    经典的AlexNet卷积神经网络，用于图像分类任务
    
    Args:
        num_classes (int): 分类数量，默认为10
    """
    
    def __init__(self, num_classes: int = 10) -> None:
        """
        初始化AlexNet模型
        
        Args:
            num_classes (int): 分类数量，默认为10
        """
        super(AlexNet, self).__init__()
        
        # 特征提取层
        self.features = nn.Sequential(
            nn.Conv2d(1, 64, kernel_size=11, stride=4, padding=2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),
            nn.Conv2d(64, 192, kernel_size=5, padding=2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),
            nn.Conv2d(192, 384, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(384, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2),
        )
        
        # 自适应池化层
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        
        # 简化分类器：从3层减少到2层，大幅减少参数
        self.classifier = nn.Sequential(
            nn.Dropout(p=0.5),  # 明确指定dropout概率
            nn.Linear(256 * 6 * 6, 512),  # 从4096降低到512
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.5),  # 明确指定dropout概率
            nn.Linear(512, num_classes),  # 直接连接到输出
        )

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
        x = x.view(x.size(0), 256 * 6 * 6)
        x = self.classifier(x)
        return x