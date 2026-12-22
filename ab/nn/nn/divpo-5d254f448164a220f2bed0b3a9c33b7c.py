import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class InvertedResidual(nn.Module):
    def __init__(self, in_channels, out_channels, stride, expand_ratio):
        super(InvertedResidual, self).__init__()
        self.stride = stride
        self.use_res_connect = self.stride == 1 and in_channels == out_channels

        hidden_dim = in_channels * expand_ratio
        self.conv = nn.Sequential(
            # pw
            nn.Conv2d(in_channels, hidden_dim, kernel_size=1, stride=1, padding=0, groups=in_channels, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True),
            # dw
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, stride=stride, padding=1, groups=hidden_dim, bias=False),
            nn.BatchNorm2d(hidden_dim),
            nn.ReLU6(inplace=True),
            # pw-linear
            nn.Conv2d(hidden_dim, out_channels, kernel_size=1, stride=1, padding=0, groups=1, bias=False),
            nn.BatchNorm2d(out_channels),
        )

    def forward(self, x):
        if self.use_res_connect:
            return x + self.conv(x)
        else:
            return self.conv(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super(Net, self).__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # derive input channels correctly
        num_classes = out_shape[0]

        # This is a simple example. A full model should be designed with a mix of standard layers,
        # inverted residuals, and attention mechanisms for best performance.
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            InvertedResidual(32, 32, 1, 1),
            InvertedResidual(32, 64, 2, 6),
            nn.MaxPool2d(kernel_size=2, stride=2),
            InvertedResidual(64, 128, 1, 6),
            nn.AdaptiveAvgPool2d((6, 6))
        )
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.fc = nn.Linear(128 * 6 * 6, num_classes)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.fc(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(self.parameters(), lr=prm.get('lr', 0.04), momentum=prm.get('momentum', 0.9))

    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()

# Auto-generated single-file script (EdgeShape)
# Dependencies are emitted in the order they are needed, so all needed contracts are present.
# Read more at https://docs.labml.ai/specs/module.html#core-contracts
# This is an edge shape contract. It's a contract that defines a function
# that can transform the input shape of a module to fit the expected output shape.
# The function should take in the input shape and return the output shape.

# ---- labml_helpers.module.edge_shape.EdgeShape ----
# ---- labml_helpers.module.edge_shape.EdgeShape ----
# ---- labml_helpers.module.edge_shape.EdgeShape ----
# ---- labml_helpers.module.edge_shape.EdgeShape ----
# ---- labml_helpers.module.edge_shape.EdgeShape ----
# ---- labml_helpers.module.edge_shape.EdgeShape ----
# ---- labml_helpers.module.edge_shape.EdgeShape ----
# ---- labml_helpers.module.edge_shape.EdgeShape ----
# ---- labml_helpers.module.edge_shape.EdgeShape ----
# ---- labml_helpers.module.edge_shape.EdgeShape ----
# ---- labml_helpers.module.edge_shape.EdgeShape ----
# ---- labml_helpers.module.edge_shape.EdgeShape ----
# ---- labml_helpers.module.edge_shape.EdgeShape ----
# ---- labml_helpers.module.edge_shape.EdgeShape ----
# ---- labml_helpers.module.edge_shape.EdgeShape ----
# ---- labml_helpers.module.edge_shape.EdgeShape ----
# ---- labml_helpers.module.edge_shape.EdgeShape ----
# ---- labml_helpers.module.edge_shape.EdgeShape ----
# ---- labml_helpers.module.edge_shape.EdgeShape ----
# ---- labml_helpers.module.edge_shape.EdgeShape ----
# ---- labml_helpers.module.edge_shape.EdgeShape ----
# ---- labml_helpers.module.edge_shape.EdgeShape ----
# ---- labml_helpers.module.edge_shape.EdgeShape ----
# ---- labml_helpers.module.edge_shape.EdgeShape ----
# ---- labml_helpers.module.edge_shape.EdgeShape ----
# ---- labml_helpers.module.edge_shape.EdgeShape ----
# ---- labml_helpers.module.edge_shape.EdgeShape ----
# ---- labml_helpers.module.edge_shape.EdgeShape ----
# ---- labml_helpers.module.edge_shape.EdgeShape ----
# ---- labml_helpers.module.edge_shape.EdgeShape ----
# ---- labml_helpers.module.edge_shape.EdgeShape ----
# ---- labml_helpers.module.edge_shape.EdgeShape ----
# ---- labml_helpers.module.edge_shape.EdgeShape ----
# ---- labml_helpers.module.edge_shape.EdgeShape ----
# ---- labml_helpers.module.edge_shape.EdgeShape ----
# ---- labml_helpers.module.edge_shape.EdgeShape ----
# ---- labml_helpers.module.edge_shape.EdgeShape ----
# ---- labml_helpers.module.edge_shape.EdgeShape ----
# ---- labml_helpers.module.edge_shape.EdgeShape ----
# ---- labml_helpers.module.edge_shape.EdgeShape ----
# ---- labml_helpers.module.edge_shape.EdgeShape ----
# ---- labml_helpers.module.edge_shape.EdgeShape ----
# ---- labml_helpers.module.edge_shape.EdgeShape ----
# ---- labml_helpers.module.edge_shape.EdgeShape ----
# ---- labml_helpers.module.edge_shape.EdgeShape ----
# ---- labml_helpers.module.edge_shape.EdgeShape ----
# ---- labml_helpers.module.edge_shape.EdgeShape ----
# ---- labml_helpers.module.edge_shape.EdgeShape ----
# ---- labml_helpers.module.edge_shape.EdgeShape ----
# ---- labml_helpers.module.edge_shape.EdgeShape ----
# ---- labml_helpers.module.edge_shape.EdgeShape ----
# ---- labml_helpers.module.