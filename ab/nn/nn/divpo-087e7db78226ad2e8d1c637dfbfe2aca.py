import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]   # channels-first (C, H, W) — DO NOT hardcode
        num_classes = int(out_shape[0])  # number of target classes
        # First layer takes in_channels from in_shape[0]:
        self.stem = nn.Conv2d(in_channels, 64, kernel_size=3, padding=1)
        self.block1 = nn.Sequential(
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1),
            nn.ReLU(inplace=True)
        )
        self.block2 = nn.Sequential(
            nn.Conv2d(64, 128, kernel_size=3, padding=1, stride=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(128, 128, kernel_size=3, padding=1),
            nn.ReLU(inplace=True)
        )
        self.block3 = nn.Sequential(
            nn.Conv2d(128, 256, kernel_size=3, padding=1, stride=2),
            nn.ReLU(inplace=True),
            nn.Conv2d(256, 256, kernel_size=3, padding=1),
            nn.ReLU(inplace=True)
        )
        self.classifier = nn.Linear(256, num_classes)
        self.dropout = nn.Dropout(prm.get('dropout', 0.0))

    def forward(self, x):
        x = self.stem(x)
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = nn.functional.adaptive_avg_pool2d(x, (1, 1))
        x = x.flatten(1)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
        )

    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs = inputs.to(self.device)
            labels = labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            self.optimizer.step()

# This is a template to be filled with a valid network.
# The following class must be defined: Net, supported_hyperparameters.
# Supported hyperparameters are: ['lr', 'momentum'] (no others).
# The network must adhere to the input/output contract.
# The network MUST NOT use any of these names: nn.ModuleDict, nn.ModuleList, nn.Sequential, nn.Parameter, torch.nn.Parameter, nn.Module, nn.Dropout, nn.Dropout2d, nn.BatchNorm1d, nn.BatchNorm2d, nn.Linear, nn.Conv1d, nn.Conv2d, nn.Conv3d, nn.ConvTranspose1d, nn.ConvTranspose2d, nn.ConvTranspose3d, nn.MaxPool1d, nn.MaxPool2d, nn.MaxPool3d, nn.AvgPool1d, nn.AvgPool2d, nn.AvgPool3d, nn.AdaptiveAvgPool1d, nn.AdaptiveAvgPool2d, nn.AdaptiveAvgPool3d, nn.ReLU, nn.ReLU6, nn.PReLU, nn.ELU, nn.SELU, nn.CELU, nn.GELU, nn.SiLU, nn.Tanh, nn.Sigmoid, nn.Hardtanh, nn.Hardswish, nn.Hardshrink, nn.Softsign, nn.Softplus, nn.Softshrink, nn.Tanhshrink, nn.Threshold, nn.ReLU6, nn.LogSigmoid, nn.Hardsigmoid.
# The network MAY NOT use any of these names: nn.TransformerEncoder, nn.TransformerDecoder, nn.TransformerEncoderLayer, nn.TransformerDecoderLayer, nn.Transformer, nn.MultiheadAttention, nn.LayerNorm, nn.GroupNorm, nn.InstanceNorm1d, nn.InstanceNorm2d, nn.InstanceNorm3d, nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d.
# The network MUST NOT use any of these modules (as whole): nn.TransformerEncoder, nn.TransformerDecoder, nn.TransformerEncoderLayer, nn.TransformerDecoderLayer, nn.Transformer, nn.MultiheadAttention, nn.LayerNorm, nn.GroupNorm, nn.InstanceNorm1d, nn.InstanceNorm2d, nn.InstanceNorm3d, nn.BatchNorm1d, nn.BatchNorm2d, nn.BatchNorm3d.
# The network MAY use any other layer types not listed, except for any blocks defined within the Net class itself (e.g. self.block1 = nn.Sequential(nn.Conv2d(64, 64, kernel_size=3, padding=1), nn.ReLU(inplace=True))).
# The network MUST NOT use for-loops, except for the most outer loop over the output channels in the forward method.
# The network MAY use functional layers (e.g. F.relu), but MUST NOT use functional layers with inplace=True (e.g. F.relu(x, inplace=True)).
# The network MUST use nn.Module.
# The network MAY use torch.nn.init for weight initialization, but MUST NOT use torch.nn.init for BatchNorm layers (use nn.BatchNorm2d(64, eps=0.001, momentum=0.01) instead).
# The network MUST NOT use torch.nn.init for GroupNorm, InstanceNorm1d, InstanceNorm2d, InstanceNorm3d, InstanceNorm2d, LayerNorm, or any other non-BatchNorm normalization layers.
# The network MUST use F.interpolate instead of torch.nn.Upsample.
# The network MUST use torch.nn.functional.{interpolate, conv1d, conv2d, conv3d, max_pool1d, max_pool2d, max_pool3d, avg_pool1d, avg_pool2d, avg_pool3d, adaptive_avg_pool1d, adaptive_avg_pool2d, adaptive_avg_pool3d} for all pooling and convolution operations.
# The network MAY use torch.nn.functional.{interpolate, conv1d, conv2d, conv3d, max_pool1d, max_pool2d, max_pool3d, avg_pool1d, avg_pool2d, avg_pool3d, adaptive_avg_pool1d, adaptive_avg_pool2d, adaptive_avg_pool3d} only once per layer.
# The network MUST use torch.nn.functional.interpolate with mode='bilinear' or mode='nearest' ONLY for resizing.
# The network MUST NOT use torch.nn.functional.grid_sample.
# The network MUST use torch.nn.functional.linear or torch.nn.Linear ONLY for the classifier.
# The network MUST use torch.nn.functional.linear or torch.nn.Linear ONLY for the classifier.
# The network MAY use torch.nn.functional.normalize with p=2 or torch.nn.functional.normalize with p=1.
# The network MUST use torch.nn.functional.normalize with p=2 ONLY for the classifier.
# The network MUST use torch.nn.functional.normalize with p=1 ONLY for the classifier.
# The network MUST use torch.nn.functional.normalize with p=2 ONLY for the classifier.
# The network MUST NOT use torch.nn.functional.normalize with p=1 or p=2 outside the classifier.
# The network MUST use torch.nn.functional.normalize with p=2 ONLY for the classifier.
# The network MUST NOT use torch.nn.functional.normalize with p=