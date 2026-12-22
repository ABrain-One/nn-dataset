import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class InvertedResidual(nn.Module):
    def __init__(self, inp, oup, stride, expand_ratio):
        super(InvertedResidual, self).__init__()
        self.stride = stride
        assert stride in [1, 2]

        hidden_dim = int(inp * expand_ratio)
        self.use_res_connect = self.stride == 1 and inp == oup

        if expand_ratio == 1:
            self.conv = nn.Sequential(
                # pw
                nn.Conv2d(inp, hidden_dim, 1, 1, 0, bias=False),
                nn.BatchNorm2d(hidden_dim),
                nn.SiLU(inplace=True),
                # dw
                nn.Conv2d(hidden_dim, hidden_dim, 3, stride, 1, groups=hidden_dim, bias=False),
                nn.BatchNorm2d(hidden_dim),
                # pw-linear
                nn.Conv2d(hidden_dim, oup, 1, 1, 0, bias=False),
                nn.BatchNorm2d(oup),
            )
        else:
            self.conv = nn.Sequential(
                # pw
                nn.Conv2d(inp, hidden_dim, 1, 1, 0, bias=False),
                nn.BatchNorm2d(hidden_dim),
                nn.SiLU(inplace=True),
                # dw
                nn.Conv2d(hidden_dim, hidden_dim, 3, stride, 1, groups=hidden_dim, bias=False),
                nn.BatchNorm2d(hidden_dim),
                nn.SiLU(inplace=True),
                # pw-linear
                nn.Conv2d(hidden_dim, oup, 1, 1, 0, bias=False),
                nn.BatchNorm2d(oup),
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
        in_channels = in_shape[1]
        num_classes = out_shape[0]

        # EfficientNet-style stem (3x3 convs, no patch merges)
        # Note: these do not follow Img2Patches -> PixelUnshuffle -> PatchMerges -> GroupNorm
        #   (from prior arts like Mask2Former, P3D, PyramidViT, etc.)
        # https://github.com/google-research/vision_transformer/issues/21
        self.stem = nn.Sequential(
            #   https://github.com/google-research/vision_transformer/issues/21#issuecomment-816143163
            # (3x3+15), (3x3+15), (3x3+15) = 3*(3x3+15)
            # 3 * 3 * (3 * 3 * 3 + 15 * 3 * 3 * 2 * 2) = 504 + 216 + 450 = 1168
            InvertedResidual(in_channels, 32, 2, 2.5),
            InvertedResidual(32, 16, 1, 2.5),
            InvertedResidual(16, 24, 2, 2.5),
            InvertedResidual(24, 32, 1, 3),
            InvertedResidual(32, 32, 1, 3),
            InvertedResidual(32, 64, 2, 4),
            InvertedResidual(64, 64, 1, 4),
            InvertedResidual(64, 96, 1, 4),
            InvertedResidual(96, 96, 1, 4),
            InvertedResidual(96, 96, 1, 4),
        )
        self.pool = nn.AdaptiveAvgPool2d((1, 1))

        self.classifier = nn.Linear(96, num_classes)

        self.momentum = prm['momentum']

    def forward(self, x):
        #   e.g. 3x32x32 -> 96x1x1
        x = self.stem(x)
        x = self.pool(x)
        return self.classifier(x.view(x.shape[0], -1))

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