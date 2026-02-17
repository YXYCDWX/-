#!/usr/bin/env python3
"""
测试经典CNN模型的功能正确性
"""

import torch
from LeNet5 import LeNet5
from AlexNet import AlexNet
from VGG系列 import VGG11, VGG13, VGG16, VGG19, VGG11_BN, VGG13_BN, VGG16_BN, VGG19_BN
from ResNet import ResNet18, ResNet34, ResNet50
from GoogLeNet系列 import InceptionV1, InceptionV3
from DenseNet系列 import DenseNet121, DenseNet169

def test_model(model_name, model_class):
    """
    测试单个模型的功能正确性
    
    Args:
        model_name (str): 模型名称
        model_class (class): 模型类
    """
    try:
        # 初始化模型
        model = model_class(num_classes=10)
        print(f"✓ 初始化 {model_name} 成功")
        
        # 创建随机输入张量 (batch_size=2, channels=1, height=224, width=224)
        input_tensor = torch.randn(2, 1, 224, 224)
        
        # 前向传播
        output = model(input_tensor)
        
        # 处理InceptionV1在训练模式下返回元组的情况
        if isinstance(output, tuple):
            # InceptionV1返回 (主输出, 辅助输出1, 辅助输出2)
            main_output = output[0]
            print(f"✓ {model_name} 前向传播成功，主输出形状: {main_output.shape}")
            # 检查主输出形状
            assert main_output.shape == (2, 10), f"主输出形状不正确，期望 (2, 10)，得到 {main_output.shape}"
        else:
            print(f"✓ {model_name} 前向传播成功，输出形状: {output.shape}")
            # 检查输出形状
            assert output.shape == (2, 10), f"输出形状不正确，期望 (2, 10)，得到 {output.shape}"
        
        return True
    except Exception as e:
        print(f"✗ {model_name} 测试失败: {e}")
        return False

def main():
    """
    测试所有模型
    """
    print("开始测试经典CNN模型...")
    print("=" * 60)
    
    # 模型列表
    models = [
        # LeNet5
        ("LeNet5", LeNet5),
        
        # AlexNet
        ("AlexNet", AlexNet),
        
        # VGG系列
        ("VGG11", VGG11),
        ("VGG13", VGG13),
        ("VGG16", VGG16),
        ("VGG19", VGG19),
        ("VGG11_BN", VGG11_BN),
        ("VGG13_BN", VGG13_BN),
        ("VGG16_BN", VGG16_BN),
        ("VGG19_BN", VGG19_BN),
        
        # ResNet系列
        ("ResNet18", ResNet18),
        ("ResNet34", ResNet34),
        ("ResNet50", ResNet50),
        
        # GoogLeNet系列
        ("InceptionV1", InceptionV1),
        ("InceptionV3", InceptionV3),
        
        # DenseNet系列
        ("DenseNet121", DenseNet121),
        ("DenseNet169", DenseNet169),
    ]
    
    # 测试结果
    results = []
    
    # 运行测试
    for model_name, model_class in models:
        print(f"\n测试 {model_name}:")
        print("-" * 30)
        success = test_model(model_name, model_class)
        results.append((model_name, success))
    
    # 汇总结果
    print("\n" + "=" * 60)
    print("测试结果汇总:")
    print("=" * 60)
    
    passed = 0
    failed = 0
    
    for model_name, success in results:
        status = "✓ 成功" if success else "✗ 失败"
        print(f"{model_name}: {status}")
        if success:
            passed += 1
        else:
            failed += 1
    
    print("\n" + "=" * 60)
    print(f"总计: {passed} 个模型通过，{failed} 个模型失败")
    
    if failed == 0:
        print("✓ 所有模型测试通过！")
    else:
        print("✗ 有模型测试失败，请检查错误信息。")

if __name__ == "__main__":
    main()
