import numpy as np
import torch
import torch.nn.functional as F
import random


# 计算信息熵
def cal_entropy(logit):
    with torch.no_grad():
        probabilities = torch.softmax(logit, dim=1)
        entropy = -torch.sum(probabilities * torch.log(probabilities + 1e-10), dim=1)
    return entropy


def get_pseudo(unlabeled_image_batch, eval_net, threshold=0.5):
    with torch.no_grad():
        logit = eval_net(unlabeled_image_batch).cuda()

    # 将 logit 转换为类别预测
    prediction = torch.argmax(F.softmax(logit, dim=1), dim=1)  # 形状为 (B, H, W)
    # 计算信息熵
    entropy = cal_entropy(logit)  # 计算熵值, 形状为 (B, H, W)
    # 生成高置信度掩码
    high_confidence_mask = entropy < threshold  # 形状为 (B, H, W) bool值
    # low_confidence_mask = entropy > threshold
    # 生成伪标签
    pseudo_labels = torch.full_like(prediction, fill_value=-1)  # 初始化为-1, 表示不可靠区域
    pseudo_labels[high_confidence_mask] = prediction[high_confidence_mask]  # 填入高置信度区域的预测类别
    return pseudo_labels, high_confidence_mask
