import torch
import torch.nn as nn

class LeNet5(nn.Module):
    """
    LeNet-5 模型实现
    
    经典的LeNet-5卷积神经网络，用于图像分类任务
    基于原始论文：Gradient-Based Learning Applied to Document Recognition
    
    Args:
        num_classes (int): 分类数量，默认为10
    """
    
    def __init__(self, num_classes: int = 10) -> None:
        """
        初始化LeNet-5模型
        
        Args:
            num_classes (int): 分类数量，默认为10
        """
        super(LeNet5, self).__init__()
        
        # 特征提取层
        self.features = nn.Sequential(
            nn.Conv2d(1, 6, kernel_size=5, stride=1, padding=0),  # C1层
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),  # S2层
            nn.Conv2d(6, 16, kernel_size=5, stride=1, padding=0),  # C3层
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)  # S4层
        )
        
        # 自适应池化层，确保特征图大小为5x5，与原始论文一致
        self.avgpool = nn.AdaptiveAvgPool2d((5, 5))
        
        # 分类器
        self.classifier = nn.Sequential(
            nn.Linear(16 * 5 * 5, 120),  # C5层
            nn.ReLU(inplace=True),
            nn.Linear(120, 84),  # F6层
            nn.ReLU(inplace=True),
            nn.Linear(84, num_classes)  # 输出层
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
        x = self.avgpool(x)  # 确保特征图大小为5x5
        x = x.view(x.size(0), -1)  # 展平
        x = self.classifier(x)
        return x