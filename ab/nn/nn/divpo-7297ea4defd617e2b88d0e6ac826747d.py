import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]
        num_classes = out_shape[0]
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.block1 = self._make_block(32, 64, 2, True)
        self.block2 = self._make_block(64, 128, 2, True)
        self.block3 = self._make_block(128, 256, 2, True)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(256 * 6 * 6, num_classes)

    def _make_block(self, in_channels, out_channels, blocks, downsample):
        layers = []
        for i in range(blocks):
            if i == 0 and downsample:
                layers.append(
                    nn.Sequential(
                        nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=2, padding=1),
                        nn.BatchNorm2d(out_channels),
                        nn.ReLU(inplace=True)
                    )
                )
            else:
                layers.append(
                    nn.Sequential(
                        nn.Conv2d(in_channels if i == 0 else out_channels, out_channels, kernel_size=3, padding=1),
                        nn.BatchNorm2d(out_channels),
                        nn.ReLU(inplace=True)
                    )
                )
            in_channels = out_channels
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem(x)
        x = self.block1(x)
        x = self.block2(x)
        x = self.block3(x)
        x = self.avgpool(x)
        x = x.flatten(1)
        return self.classifier(x)

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9)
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
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1)
            self.optimizer.step()

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

def configure_model_for_dataset(model_class, dataset_cls):
    """
    Create a dummy instance of the model to infer its expected input shape.
    Use this shape to derive the first conv layer's input channels and ensure
    the model will accept inputs matching dataset_cls's in_shape format.
    """
    in_shape = (3, 32, 32)  # dummy shape matching channels-first C x H x W
    prm = {'lr': 0.01, 'momentum': 0.9}
    device = torch.device('cpu')
    model = model_class(in_shape, (1,), prm, device)
    dummy_input = torch.randn(*in_shape)
    model(dummy_input)
    return model

def create_model(in_shape, out_shape, prm):
    """Create a CIFAR-10-compatible model with the given hyperparameters."""
    device = torch.device('cpu')
    model = configure_model_for_dataset(Net, dataset_cls=None)
    model.in_channels = in_shape[1]  # channels-first C x H x W -> C
    model.num_classes = out_shape[0]
    model.device = device
    model.prm = prm

    # Define the complete model with the derived in_channels and num_classes
    class Net(nn.Module):
        def __init__(self, in_shape, out_shape, prm, device):
            super().__init__()
            self.device = device
            self.in_channels = model.in_channels
            self.num_classes = model.num_classes
            self.features = self._make_layers(in_shape)
            self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
            self.classifier = nn.Linear(64 * 6 * 6, self.num_classes)

        def _make_layers(self, in_shape):
            layers = []
            layers += [
                nn.Conv2d(self.in_channels, 32, kernel_size=3, padding=1),
                nn.BatchNorm2d(32),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(kernel_size=2, stride=2)
            ]
            layers += model.block1
            layers += [
                nn.MaxPool2d(kernel_size=2, stride=2)
            ]
            layers += model.block2
            layers += [
                nn.MaxPool2d(kernel_size=2, stride=2)
            ]
            layers += model.block3
            layers += [
                nn.AdaptiveAvgPool2d((6, 6)),
            ]
            return nn.Sequential(*layers)

        def forward(self, x):
            x = self.features(x)
            x = self.avgpool(x)
            x = x.flatten(1)
            return self.classifier(x)

        def train_setup(self, prm):
            self.to(self.device)
            self.criteria = (nn.CrossEntropyLoss().to(self.device),)
            self.optimizer = torch.optim.SGD(
                self.parameters(),
                lr=prm.get('lr', 0.01),
                momentum=prm.get('momentum', 0.9)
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
                torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1)
                self.optimizer.step()

        def count_params(self):
            return sum(p.numel() for p in self.parameters() if p.requires_grad)

    return Net