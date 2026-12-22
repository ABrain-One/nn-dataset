import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class InplaceABN(nn.Module):
    """
    In-place Activated BatchNorm.
    """
    def __init__(self, num_features, activation=nn.ReLU(inplace=False), slope=0.05, eps=1e-5, momentum=0.1):
        """
        BatchNorm2d with activation.

        Args:
            num_features: The number of channels expected in input.
            activation: The activation to apply.
            slope: The slope for the leaky relu. Only used if activation is set to 'leaky_relu'.
            eps: A value added to the denominator for numerical stability.
            momentum: The value used for the running_mean and running_var computation.
        """
        super(InplaceABN, self).__init__()
        self.bn = nn.BatchNorm2d(num_features, momentum=momentum, eps=eps)
        self.activation = activation
        self.slope = slope

    def forward(self, x):
        x = self.bn(x)
        if self.activation is not None:
            if self.activation == nn.LeakyReLU:
                x = nn.functional.leaky_relu(x, negative_slope=self.slope, inplace=True)
            else:
                x = self.activation(x)
        return x

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.features = nn.Sequential(
            nn.Conv2d(in_channels=in_shape[1], out_channels=32, kernel_size=3, stride=1, padding=1),
            InplaceABN(32),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(in_channels=32, out_channels=64, kernel_size=3, stride=1, padding=1),
            InplaceABN(64),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout(p=0.25),
            nn.Conv2d(in_channels=64, out_channels=128, kernel_size=3, stride=1, padding=1),
            InplaceABN(128),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(128 * 6 * 6, out_shape[0])
        self.dropout = nn.Dropout(p=prm.get('dropout', 0.25))
        self._initialize_weights()

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.dropout(x)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.04),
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
            nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, InplaceABN):
                nn.init.constant_(m.bn.weight, 1)
                nn.init.constant_(m.bn.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)