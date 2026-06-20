import torch
import torch.nn as nn
import torch.nn.functional as F

class SoftTargetCrossEntropy(nn.Module):

    def __init__(self):
        super(SoftTargetCrossEntropy, self).__init__()

    def forward(self, x: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        loss = torch.sum(-target * F.log_softmax(x, dim=-1), dim=-1)
        return loss.mean()

# 定义知识蒸馏损失函数
class KLDLoss(nn.Module):
    def __init__(self, w_h=0.5, temperature=1):

        super(KLDLoss, self).__init__()
        self.w_h = w_h
        self.temperature = temperature
        self.hard_loss_fn = SoftTargetCrossEntropy()
        # self.conv = nn.Linear(384, 768)
        
        
    def forward(self, l_1, l_2, labels):

        hard_loss = self.w_h * self.hard_loss_fn(l_1, labels)

        kld_loss = (1 - self.w_h) * self.kd_loss_fn(l_1, l_2)


        total_loss = hard_loss + kld_loss



        return total_loss, kld_loss

    def kd_loss_fn(self, l_1, l_2):
        """计算KL散度损失"""
        # logit loss
        soft_teacher = F.softmax(l_2 / self.temperature, dim=-1)
        soft_student = F.log_softmax(l_1 / self.temperature, dim=-1)
        kld_loss = (self.temperature ** 2) * F.kl_div(soft_student, soft_teacher, reduction='batchmean')


        return kld_loss