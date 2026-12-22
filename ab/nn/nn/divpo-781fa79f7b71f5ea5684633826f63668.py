import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class InvertedResidual(nn.Module):
    def __init__(self, in_channels, out_channels, stride, expand_ratio):
        super().__init__()
        hidden_dim = round(in_channels * expand_ratio)
        self.use_res_connect = stride == 1 and in_channels == out_channels
        self.conv = nn.Sequential(
            # Depthwise
            nn.Conv2d(in_channels, in_channels, 3, stride, 1, groups=in_channels, bias=False),
            nn.BatchNorm2d(in_channels),
            nn.SiLU(),
            # Pointwise
            nn.Conv2d(in_channels, hidden_dim, 1, 1, 0, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.SiLU(),
            # Pointwise
            nn.Conv2d(hidden_dim, out_channels, 1, 1, 0, bias=False),
            nn.BatchNorm2d(out_channels),
        )

    def forward(self, x):
        if self.use_res_connect:
            return x + self.conv(x)
        else:
            return self.conv(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.features = nn.Sequential(
            nn.Conv2d(in_channels=in_shape[1], out_channels=32, kernel_size=3, stride=2, padding=1),
            nn.SiLU(),
            nn.BatchNorm2d(32),
            nn.Conv2d(32, 32, 3, 1, 1),
            nn.SiLU(),
            nn.BatchNorm2d(32),
            nn.Conv2d(32, 32, 3, 1, 1),
            nn.SiLU(),
            nn.BatchNorm2d(32),
            nn.MaxPool2d(2, 2),
            InvertedResidual(32, 32, 1, 2),
            InvertedResidual(32, 32, 1, 2),
            nn.AdaptiveAvgPool2d((6, 6)),
        )
        self.classifier = nn.Linear(32 * 6 * 6, out_shape[0])
        self.dropout = nn.Dropout(p=prm.get('dropout', 0.0))
        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
        )

    def forward(self, x):
        x = self.features(x)
        x = x.flatten(1)
        x = self.dropout(x)
        x = self.classifier(x)
        return x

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

# Auto-generated single-stage SSD structure
# _C.MODEL.SSD.BACKBONE_OUT_CHANNELS = {stage: 16, 2: 32, 3: 48, 4: 64, 5: 80, 6: 96}
# _C.MODEL.SSD.DIM_EXPANSION_FACTOR = 2
# _C.MODEL.SSD.IN_CHANNELS = 32
# _C.MODEL.SSD.NUM_CLASSES = 100
# _C.MODEL.SSD.NUM_CONVS = 4
# _C.MODEL.SSD.NUM_MIDDLE_CONVS = 2
# _C.MODEL.SSD.NUM_PRIORS = {stage: 6, 2: 6, 3: 6, 4: 6, 5: 6, 6: 6}
# _C.MODEL.SSD.OUT_CHANNELS = {stage: 16, 2: 32, 3: 48, 4: 64, 5: 80, 6: 96}
# _C.MODEL.SSD.PRI_ANCHOR_SIZE = 32
# _C.MODEL.SSD.PRI_ASPECT_RATIOS = (2, 3)
# _C.MODEL.SSD.PRI_BASE_SIZE = 304
# _C.MODEL.SSD.PRI_SCALE_FACTORS = (8, 16, 32)
# _C.MODEL.SSD.USE_DEPTHWISE = True
# _C.MODEL.SSD.USE_INT = True
# _C.MODEL.SSD.USE_SILE = True
# _C.MODEL.SSD.USE_SYNC_BN = False
# _C.MODEL.SSD.WITH_EXTRA_CONVS = False
# _C.MODEL.SSD.WITH_OUT_SILU = True
# _C.MODEL.SSD.WITH_OUT_V1_RELU = True
# _C.MODEL.SSD.WITH_OUT_V2_RELU = True
# _C.MODEL.SSD.WITH_OUT_V3_RELU = True
# _C.MODEL.SSD.WITH_OUT_V4_RELU = True
# _C.MODEL.SSD.WITH_OUT_V5_RELU = True
# _C.MODEL.SSD.WITH_OUT_V6_RELU = True
# _C.MODEL.SSD.WITH_OUT_V7_RELU = True
# _C.MODEL.SSD.WITH_OUT_V8_RELU = True
# _C.MODEL.SSD.WITH_OUT_V9_RELU = True
# _C.MODEL.SSD.WITH_OUT_V10_RELU = True
# _C.MODEL.SSD.WITH_OUT_V11_RELU = True
# _C.MODEL.SSD.WITH_OUT_V12_RELU = True
# _C.MODEL.SSD.WITH_OUT_V13_RELU = True
# _C.MODEL.SSD.WITH_OUT_V14_RELU = True
# _C.MODEL.SSD.WITH_OUT_V15_RELU = True
# _C.MODEL.SSD.WITH_OUT_V16_RELU = True
# _C.MODEL.SSD.WITH_OUT_V17_RELU = True
# _C.MODEL.SSD.WITH_OUT_V18_RELU = True
# _C.MODEL.SSD.WITH_OUT_V19_RELU = True
# _C.MODEL.SSD.WITH_OUT_V20_RELU = True
# _C.MODEL.SSD.WITH_OUT_V21_RELU = True
# _C.MODEL.SSD.WITH_OUT_V22_RELU = True
# _C.MODEL.SSD.WITH_OUT_V23_RELU = True
# _C.MODEL.SSD.WITH_OUT_V24_RELU = True
# _C.MODEL.SSD.WITH_OUT_V25_RELU = True
# _C.MODEL.SSD.WITH_OUT_V26_RELU = True
# _C.MODEL.SSD.WITH_OUT_V27_RELU = True
# _C.MODEL.SSD.WITH_OUT_V28