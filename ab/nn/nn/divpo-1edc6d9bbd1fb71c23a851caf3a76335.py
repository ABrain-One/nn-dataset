import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class InvertedResidual(nn.Module):
    def __init__(self, inp, oup, stride, expand_ratio):
        super(InvertedResidual, self).__init__()
        self.stride = stride
        self.use_res_connect = self.stride == 1 and inp == oup

        self._inverted_residual = nn.Sequential(
            # t channels
            nn.Conv2d(inp, inp * expand_ratio, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(inp * expand_ratio),
            nn.ReLU6(inplace=True),
            # k3
            nn.Conv2d(inp * expand_ratio, inp * expand_ratio, kernel_size=3, stride=stride, padding=1, groups=inp * expand_ratio, bias=False),
            nn.BatchNorm2d(inp * expand_ratio),
            nn.ReLU6(inplace=True),
            # t' channels
            nn.Conv2d(inp * expand_ratio, oup, kernel_size=1, stride=1, padding=0, bias=False),
            nn.BatchNorm2d(oup),
        )

    def forward(self, x):
        if self.use_res_connect:
            return x + self._inverted_residual(x)
        else:
            return self._inverted_residual(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]  # channels-first (C, H, W)
        num_classes = out_shape[0]
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
            nn.MaxPool2d(kernel_size=3, stride=2, padding=1),
        )
        self.block1 = InvertedResidual(32, 32, 1, 1)
        self.block2 = InvertedResidual(32, 32, 1, 2)
        self.block3 = InvertedResidual(32, 64, 2, 4)
        self.block4 = InvertedResidual(64, 64, 1, 4)
        self.block5 = InvertedResidual(64, 128, 2, 4)
        self.block6 = InvertedResidual(128, 128, 1, 4)
        self.block7 = InvertedResidual(128, 256, 2, 4)
        self.block8 = InvertedResidual(256, 256, 1, 4)
        self.block9 = InvertedResidual(256, 256, 1, 4)
        self.block10 = InvertedResidual(256, 512, 2, 4)
        self.block11 = InvertedResidual(512, 512, 1, 4)
        self.block12 = InvertedResidual(512, 512, 1, 4)
        self.pool = nn.AdaptiveAvgPool2d((6, 6))
        self.dropout = nn.Dropout(p=0.2)
        self.classifier = nn.Linear(512 * 6 * 6, num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.block4(x)
        x = self.block5(x)
        x = self.block6(x)
        x = self.block7(x)
        x = self.block8(x)
        x = self.block9(x)
        x = self.block10(x)
        x = self.block11(x)
        x = self.block12(x)
        x = self.pool(x)
        x = x.flatten(1)
        x = self.dropout(x)
        return self.classifier(x)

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

# Please add the following block if you need it
class PatchEmbedding(nn.Module):
    """
    Embed patches into a fixed vector.
    """

    def __init__(
        self,
        image_size: int = 224,
        patch_size: int = 16,
        in_channels: int = 3,
        embed_dim: int = 768,
    ):
        super().__init__()
        num_patches = (image_size // patch_size) ** 2
        self.patch_embedding = nn.Conv2d(
            in_channels=in_channels,
            out_channels=embed_dim,
            kernel_size=patch_size,
            stride=patch_size,
        )
        self.cls_token = nn.Parameter(torch.zeros(1, 1, embed_dim))
        self.positions = nn.Parameter(torch.zeros(1, num_patches + 1, embed_dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, C, H, W = x.shape
        x = self.patch_embedding(x)  # shape: [*, H/P, W/P, P**2*C]
        x = x.flatten(2).transpose(1, 2)  # shape: [*, P**2*C, H/P*W/P]
        cls_tokens = self.cls_token.expand(B, -1, -1)
        x = torch.cat((cls_tokens, x), dim=1)  # shape: [*, P**2*C+1, H/P*W/P]
        x = x + self.positions  # [*, P**2*C+1, H/P*W/P]
        return x

# This is the entry point of the module, and the only class that will be exported.
# Please ensure that this class is defined, and there is no additional code here.
class AutoTranformerClassifier(nn.Module):

    def __init__(self, model_config, **kwargs):
        super().__init__()
        _num_classes = int(model_config['num_classes'])
        _channels = int(model_config['input_shape'][1])
        _shape = tuple(int(i) for i in model_config['input_shape'][2:])
        _dropout = float(model_config['dropout']) if 'dropout' in model_config else None
        _lr = float(model_config['lr'])
        _momentum = float(model_config['momentum'])
        self._hyperparameters = {'lr': _lr, 'momentum': _momentum}

        self._channels = 3 if _channels == 3 else _channels
        self.features = self.build_features(_shape)
        self._last_channels = 32
        _channels = 32
        _self = self
        _patch_size = 8
        _layers = 0
        self._blocks = PatchEmbedding(image_size=_shape[0], patch_size=_patch_size)

        _layers = 0
        _layers = max(_layers, 1)