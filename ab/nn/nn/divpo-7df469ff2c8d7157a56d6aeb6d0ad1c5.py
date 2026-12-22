import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W) — DO NOT hardcode
        num_classes = out_shape[0]  # number of target classes
        self.learning_rate = prm.get('lr', 0.01)
        self.momentum = prm.get('momentum', 0.9)

        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(32, 64, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.AdaptiveAvgPool2d((6, 6))
        )
        self.classifier = nn.Sequential(
            nn.Dropout(p=0.2),
            nn.Linear(64 * 6 * 6, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=self.learning_rate,
            momentum=self.momentum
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

def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def analyze_resource_requirements(in_shape, out_shape, prm):
    # Generate an empty Net instance to estimate params
    dummy_net = Net(in_shape, out_shape, prm, device=torch.device('cpu'))
    estimated_params = count_params(dummy_net)

    return {
        'in_channels': in_shape[1],  # channels-first (C, H, W)
        'out_channels': [32, 64],   # layers we will design with
        'resolution': [32, 32],     # input resolution for first conv
        'total_params': estimated_params,
        'learning_rate': prm.get('lr', 0.01),
        'momentum': prm.get('momentum', 0.9)
    }

def create_model(in_shape, out_shape, prm):
    analysis_results = analyze_resource_requirements(in_shape, out_shape, prm)
    in_channels = analysis_results['in_channels']
    channels_32 = analysis_results['out_channels'][0]
    channels_64 = analysis_results['out_channels'][1]
    in_resolution = analysis_results['resolution']
    total_params = analysis_results['total_params']
    learning_rate = analysis_results['learning_rate']
    momentum = analysis_results['momentum']

    # Design a simple feature extractor with the following structure:
    # (channels_32, 32x32 -> 16x16) -> (channels_64, 16x16 -> 8x8) -> AdaptiveAvgPool2d(6x6)

    model = Net(
        in_shape=in_shape,
        out_shape=out_shape,
        prm={
            'lr': learning_rate,
            'momentum': momentum
        },
        device=torch.device('cpu')
    )

    assert count_params(model) <= 500000, 'Total parameters exceed limit.'
    return model