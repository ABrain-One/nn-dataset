import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]  # channels-first (C, H, W)
        num_classes = out_shape[0]  # number of target classes
        # First layer takes input channels from in_shape[1]:
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True)
        )
        self.layers = nn.Sequential(
            # Inverted residual blocks
            # e.g. nn.Sequential(Block(32, 32, 3, 1, 1, 1), Block(32, 32, 3, 1, 1, 1))
            # ... repeat blocks to total at least 10 but no more than 500000 params ...
            nn.AdaptiveAvgPool2d((6, 6)),
            nn.Flatten(),
            nn.Linear(32 * 6 * 6, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=prm.get('dropout', 0.3)),
            nn.Linear(512, num_classes)
        )
        # Parameters within limit:
        self._calulate_params()

    def _calulate_params(self):
        total_params = sum(p.numel() for p in self.parameters())
        for _ in range(5):
            layer_params = sum(p.numel() for p in self.stem.parameters()) + \
                           sum(p.numel() for p in self.layers.parameters())
            if total_params - layer_params <= 500000:
                break
            # Remove the layer with the most parameters to stay under the limit
            if layer_params > total_params:
                # Remove the last added layer
                if isinstance(self.layers[-1], nn.Sequential):
                    self.layers = nn.Sequential(*self.layers[:-1])
                else:
                    self.layers = nn.Sequential(*self.layers[:-2])
            else:
                # Remove the layer with the most parameters
                max_params_layer = max(self.layers, key=lambda x: sum(p.numel() for p in x.parameters()))
                self.layers.remove(max_params_layer)
            total_params = sum(p.numel() for p in self.parameters())

    def forward(self, x):
        x = self.stem(x)
        x = self.layers(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
            weight_decay=prm.get('weight_decay', 0.0005)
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