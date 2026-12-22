import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class InvertedResidual(nn.Module):
    def __init__(self, in_channels, out_channels, stride, expand_ratio):
        super().__init__()
        self.stride = stride
        self.use_res_connect = self.stride == 1 and in_channels == out_channels

        layers = []
        layers.append(nn.Conv2d(in_channels, in_channels * expand_ratio, kernel_size=1, stride=1, padding=0, groups=in_channels, bias=False))
        layers.append(nn.BatchNorm2d(in_channels * expand_ratio))
        layers.append(nn.ReLU6(inplace=False))

        layers.append(nn.Conv2d(in_channels * expand_ratio, in_channels * expand_ratio, kernel_size=3, stride=stride, padding=1, groups=in_channels * expand_ratio, bias=False))
        layers.append(nn.BatchNorm2d(in_channels * expand_ratio))
        layers.append(nn.ReLU6(inplace=False))

        layers.append(nn.Conv2d(in_channels * expand_ratio, out_channels, kernel_size=1, stride=1, padding=0, groups=1, bias=False))
        layers.append(nn.BatchNorm2d(out_channels))

        self.conv = nn.Sequential(*layers)

    def forward(self, x):
        if self.use_res_connect:
            return x + self.conv(x)
        else:
            return self.conv(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]
        num_classes = out_shape[0]
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=False),
            nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=False),
            nn.MaxPool2d(kernel_size=2, stride=2),
            InvertedResidual(32, 32, 1, 6),
            InvertedResidual(32, 64, 2, 6),
            InvertedResidual(64, 64, 1, 6),
            nn.MaxPool2d(kernel_size=2, stride=2),
        )
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(64 * 6 * 6, num_classes)

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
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

    def __str__(self):
        return f'{len(list(self.children()))} layers: {list(self.children())}'


# Training strategy (you can tweak this parameter or keep as-is):
# --momentum: 0.83
# ----lr: 0.01
# ----dropout: 0.3
# ----weight_decay: 1e-06
# Learning rate policy: cosine decay
# Optimizer: SGD (SGD, Adam, RMSProp are all acceptable)
# Loss: cross-entropy
# Batch size: 16
# Gradient clipping: 3
# Random jittering (resizing): 0.2 (0.15 <= scale <= 0.25)
# Epochs: 3 (2 <= epochs <= 3)
# Data shard: 678 (select 678 from CIFAR100)
# Target latency: 6.2ms (edge-friendly, single-size only)
# Target size: --param-count 500000 (efficient up to 500000 parameters)
# --smoothing: 0.1
# Weight decay is optional. Use prm['weight_decay'] to read from hyperparameter set.
# Do not use torch.nn.CrossEntropyLoss or torch.nn.NLLLoss, use torch.nn.functional.cross_entropy instead.
# --dropout must be applied to nn.Dropout and not nn.Dropout2d.
# If you drop layers: NO, drop only on residual branches. Keep original: Conv, BN, ReLU.
# If you add layers: NO, value <= 2. Fuse block and shortcut with same Conv/BN/Act.
# Keep input channels same across the shortcut branch: if you add, keep 32.
# Use in1.fuse() and in2.fuse() to fuse blocks.
#       Fuse (Conv-BN-Act) into Conv or (Conv-Act-BN) into Act.
#       No group norm, no layer norm, no sync batch norm.
# No pretrained weights, add only (no ResNet50, no EfficientNet).
#       No Conv2/3/4d, no ConvTranspose2/3/4d.
#       No inplace, no hard-coded stride>2, no stride>1 for odd-even dims.
#       No in2d or in2_transpose (no inverted residual path2).
# Use in_shape=(3, 224, 224) or (3, 112, 112) or (3, 56, 56) for efficient shapes.
# Output model code under 800 lines (already checked by eval).
#               Follow PyTorch design patterns for blocks and routing.
#               Use ABN-EMA (or ABN-EMA-E) to enable fast training:
#               https://arxiv.org/pdf/2103.02237.pdf (EMA: --ema-decay 0.9999)
#               https://github.com/kornia/kornia/blob/master/kornia/enhance/abn.py#L17
#               https://github.com/pytorch/pytorch/issues/8367#issuecomment-495102892
#               Use efficient depth-wise conv for efficient feature mixing:
#               https://kornia.readthedocs.io/en/latest/_modules/kornia/filters/filter.html#depthwise_separable_conv2d
#               Use torch.jit.script for all blocks, routing, and forward() (do not use torch.jit.script on layers or blocks).
#               Use torch.jit.trace or torch.jit.freeze for efficient deployment.
#               Use torch.quantization.quantize_dynamic (or FX-based) for quantization.
#               Use torch.utils.mobile_optimizer.optimize_for_mobile for efficient export (do not use export/onnx or torchscript).
#               Do not use torch.nn.ModuleList, use custom list-style routing.
#               Use num_classes=100 for target dataset.
#               Use torch.fx.symbolic_trace for efficient scripting (do not use torch.fx.symbolic_functionalize).
#               Use in_channels=3, out_channels=3 for RGB-out.
#               Do not use in_channels=2, out_channels=2 for YUV-out.
#               Do not use in_channels=4, out_channels=4 for RGBA-out.
#               Use num_classes=3 (or 2, 4, or 5