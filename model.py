import torch
import torch.nn as nn #Layers for building neural networks
import torch.nn.functional as F #Functional interface for neural network operations
from torch.nn.utils.parametrizations import weight_norm #Magnitude & direction 분리하는 weight normalization 기법
from torchvision.models import resnet18, ResNet18_Weights #Pre-trained ResNet18 model and weights



class Chomp1d(nn.Module):
    """Remove padding from the end of the sequence (to preserve causality)."""
    def __init__(self, chomp_size):
        super().__init__() 
        self.chomp_size = chomp_size

    def forward(self, x):
        return x if self.chomp_size == 0 else x[:, :, :-self.chomp_size] 


class TemporalBlock(nn.Module):
    """
    Single block in TCN with dilated causal convolution.

        Args:
            in_channels: Input channel dimension.
            out_channels: Output channel dimension.

        Residual Block Design:
            - Designed to preserve original input information while learning only 
            residual mappings (incremental changes).
            - Architecture: (Conv -> Chomp -> ReLU -> Dropout) x 2.
            - Why two convolutions? 
            1. Increases expressive power to capture complex temporal patterns.
            2. Enables non-linear temporal corrections via y = x + W2(σ(W1x)) 
                instead of a simple linear transformation.
    """
    def __init__(self, in_channels, out_channels, kernel_size, stride, dilation, padding, dropout):
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size,
                               stride=stride, padding=padding, dilation=dilation) 
        self.chomp1 = Chomp1d(padding) 
        self.relu1 = nn.ReLU() 
        self.dropout1 = nn.Dropout(dropout)

        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size,
                               stride=stride, padding=padding, dilation=dilation)
        self.chomp2 = Chomp1d(padding) 
        self.relu2 = nn.ReLU() 
        self.dropout2 = nn.Dropout(dropout) 

        self.net = nn.Sequential(self.conv1, self.chomp1, self.relu1, self.dropout1,
                                 self.conv2, self.chomp2, self.relu2, self.dropout2)
        self.downsample = (nn.Conv1d(in_channels, out_channels, 1)) if in_channels != out_channels else None #Channel matching
        self.relu = nn.ReLU() #활성화 함수

    def forward(self, x):
        out = self.net(x) #순차적으로 층 통과
        res = x if self.downsample is None else self.downsample(x) #Channel matching
        return self.relu(out + res)  

class TemporalConvNet(nn.Module):
    """Stacked Temporal Blocks."""
    def __init__(self, num_inputs, num_channels, kernel_size=3, dropout=0.3):
        super().__init__()
        layers = []
        num_levels = len(num_channels) #the num of blocks
        for i in range(num_levels):
            dilation_size = 2 ** i #dilation
            in_channels = num_inputs if i == 0 else num_channels[i - 1] #Initial block matches input dim; remaining blocks match hidden/output dim.
            out_channels = num_channels[i]
            layers += [TemporalBlock(in_channels, out_channels, kernel_size, stride=1, dilation=dilation_size,
                                     padding=(kernel_size-1) * dilation_size, dropout=dropout)] 
        self.network = nn.Sequential(*layers) 

    def forward(self, x):
        return self.network(x) 
    
class CacaPredictor(nn.Module):
    """
    CNN + TCN + MLP model for per-frame prediction (e.g., event detection in videos).
    """
    def __init__(self, tcn_channels=[256, 256], dropout=0.3):
        super().__init__()

        # 1. CNN for spatial features
        base_cnn = resnet18(weights=ResNet18_Weights.DEFAULT) 
        modules = list(base_cnn.children())[:-1]  
        self.cnn = nn.Sequential(*modules) 
        self.cnn_output_dim = 512

        # 2. TCN for temporal modeling
        self.tcn = TemporalConvNet(num_inputs=self.cnn_output_dim,
                                   num_channels=tcn_channels,
                                   kernel_size=3,
                                   dropout=dropout)
        self.tcn_output_dim = tcn_channels[-1] 

        # 3. MLP head
        self.head = nn.Sequential(
            nn.Linear(self.tcn_output_dim, 128),
            nn.ReLU(),
            nn.Dropout(dropout),
            nn.Linear(128, 1)
        )

    def forward(self, x):
        """
        Args:
            x: [B, T, 3, H, W]
        Returns:
            preds: [B, T]
        """
        B, T, C, H, W = x.shape
        x = x.view(B * T, C, H, W)                         # [B*T, 3, H, W]
        features = self.cnn(x).squeeze(-1).squeeze(-1)     # [B*T, 512]
        features = features.view(B, T, self.cnn_output_dim)  # [B, T, 512]

        # TCN expects [B, C, T]
        features = features.transpose(1, 2)                # [B, 512, T]
        tcn_out = self.tcn(features)                       # [B, C_out, T]
        tcn_out = tcn_out.transpose(1, 2)                  # [B, T, C_out]

        preds = self.head(tcn_out).squeeze(-1)             # [B, T]
        return preds
