import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        num_classes = out_shape[0]
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer1 = self._make_layer(32, 32, 3, 1)
        self.layer2 = self._make_layer(32, 64, 3, 2)
        self.layer3 = self._make_layer(64, 128, 3, 2)
        self.avg_pool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Sequential(
            nn.Dropout(p=0.5),
            nn.Linear(128 * 6 * 6, 1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, num_classes)
        )

    def _make_layer(self, in_channels, out_channels, blocks, stride):
        layers = [nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)]
        layers += [nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True)]
        for _ in range(blocks - 1):
            layers += [nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False),
                       nn.BatchNorm2d(out_channels),
                       nn.ReLU(inplace=True)]
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.avg_pool(x)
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
            torch.nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()

def check_shape(shape):
    assert len(shape) == 4, 'Input channels must be part of first batch dimension'
    assert shape[1] in [1, 3, 64], 'First convolution input channels must be 1, 3 or 64'

def get_workspace_size(in_shape):
    check_shape(in_shape)
    net = Net(in_shape, out_shape=(64,), prm={'lr': 0.01, 'momentum': 0.9}, device=torch.device('cpu'))
    return torch.tensor([p.numel() for p in net.parameters() if p.requires_grad], dtype=torch.float32).sum().item()

def main():
    in_shape = (3, 32, 32)  # (batch, channels, height, width)
    out_shape = (64,)
    prm = {'lr': 0.01, 'momentum': 0.9}
    device = torch.device('cpu')

    net = Net(in_shape, out_shape, prm, device)
    total_params = sum(p.numel() for p in net.parameters())
    assert total_params <= 500000, f'Total params {total_params} exceed limit of 500000'

    for param_tensor in net.state_dict():
        assert param_tensor.requires_grad, f'No gradient found for {param_tensor}'

    workspace_size = get_workspace_size(in_shape)
    assert workspace_size <= 400000000, f'Workspace size {workspace_size} exceeds edge-friendly limit of 400000000'

    print(f'Total params: {total_params}')
    print(f'Workspace size: {workspace_size}')

if __name__ == '__main__':
    main()