import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class InvertedResidual(nn.Module):
    def __init__(self, in_channels, out_channels, stride, expand_ratio):
        super().__init__()
        hidden_dim = round(in_channels * expand_ratio)
        self.use_res_connect = stride == 1 and in_channels == out_channels

        layers = []
        if expand_ratio != 1:
            layers.extend([
                nn.Conv2d(in_channels, hidden_dim, kernel_size=1, stride=1, padding=0, bias=False),
                nn.BatchNorm2d(hidden_dim),
                nn.ReLU6(inplace=True)
            ])

        layers.extend([
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, stride=stride, padding=1, groups=hidden_dim, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True)
        ])

        layers.append(nn.Conv2d(hidden_dim, out_channels, kernel_size=1, stride=1, padding=0, bias=False))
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
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # derive input channels
        num_classes = out_shape[0]
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
            nn.Conv2d(32, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU6(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            InvertedResidual(32, 64, stride=2, expand_ratio=3),
            InvertedResidual(64, 128, stride=2, expand_ratio=4),
            nn.AdaptiveAvgPool2d((6, 6))
        )
        self._dropout = nn.Dropout(p=prm.get('dropout', 0.0))
        self.classifier = nn.Linear(128 * 6 * 6, num_classes)

    def forward(self, x):
        x = self.features(x)
        x = self._dropout(x)
        B = x.shape[0]
        x = x.view(B, -1)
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

# Inline GPU-compatible layer/functional samples:
# _rot90=lambda x:torch.rot90(x,k=1,dims=(3,4));
# _RandomErasing=lambda:nn.Module(lambda!x:x);
# _rot_cat=lambda x:torch.cat([_rot90(x),x,x,x,x,x],dim=0);
#   _&_ = lambda x,y: _rot_cat(x,y);
# x =       \
#    \
#
#   \
#   \
#   \
#
#   \
#    \
#
#  \
#   \
#   \
#
#   \
#    \
#
#  \
#   \
#   \
#
#   \
#    \
#
#  \
#   \
#   \
#
#   \
#    \
#
#  \
#   \
#   \
#
#   \
#    \
#
#  \
#   \
#   \
#
#   \
#    \
#
#  \
#   \
#   \
#
#   \
#    \
#
#  \
#   \
#   \
#
#   \
#    \
#
#  \
#   \
#   \
#
#   \
#    \
#
#  \
#   \
#   \
#
#   \
#    \
#
#  \
#   \
#   \
#
#   \
#    \
#
#  \
#   \
#   \
#
#   \
#    \
#
#  \
#   \
#   \
#
#   \
#    \
#
#  \
#   \
#   \
#
#   \
#    \
#
#  \
#   \
#   \
#
#   \
#    \
#
#  \
#   \
#   \
#
#   \
#    \
#
#  \
#   \
#   \
#
#   \
#    \
#
#  \
#   \
#   \
#
#   \
#    \
#
#  \
#   \
#   \
#
#   \
#    \
#
#  \
#   \
#   \
#
#   \
#    \
#
#  \
#   \
#   \
#
#   \
#    \
#
#  \
#   \
#   \
#
#   \
#    \
#
#  \
#   \
#   \
#
#   \
#    \
#
#  \
#   \
#   \
#
#   \
#    \
#
#  \
#   \
#   \
#
#   \
#    \
#
#  \
#   \
#   \
#
#   \
#    \
#
#  \
#   \
#   \
#
#   \
#    \
#
#  \
#   \
#   \
#
#   \
#    \
#
#  \
#   \
#   \
#
#   \
#    \
#
#  \
#   \
#   \
#
#   \
#    \
#
#  \
#   \
#   \
#
#   \
#    \
#
#  \
#   \
#   \
#
#   \
#    \
#
#  \
#   \
#   \
#
#   \
#    \
#
#  \
#   \
#   \
#
#   \
#    \
#
#  \
#   \
#   \
#
#   \
#    \
#
#  \
#   \
#   \
#
#   \
#    \
#
#  \
#   \
#   \
#
#   \
#    \
#
#  \
#   \
#   \
#
#   \
#    \
#
#  \
#   \
#   \
#
#   \
#    \
#
#  \
#   \
#