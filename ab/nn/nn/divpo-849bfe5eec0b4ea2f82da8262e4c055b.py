import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # derive input channels
        self.num_classes = out_shape[0]
        self.learning_rate = prm.get('lr', 0.01)
        self.momentum = prm.get('momentum', 0.9)

        self.features = nn.Sequential(
            nn.Conv2d(self.in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.AdaptiveAvgPool2d((6, 6))
        )
        self.classifier = nn.Sequential(
            nn.Dropout(p=0.2),
            nn.Linear(64 * 6 * 6, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, self.num_classes)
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

def get_input_shape(batch_size):
    # Use (batch, channels, height, width) to align with evaluation input
    return (batch_size, 3, 32, 32)

def train_setup(net, prm):
    device = torch.device('cpu')  # edge-friendly setup for latency
    net.train_setup(prm)
    net.to(device)
    return net, device

def learn(net, train_data):
    net.learn(train_data)
    return net

def get_best_channels(input_shape, prm):
    # Analyze channels for best layer, use (C, H, W) for conv layer shape
    return [3, 32, 32]  # example; replace with your analysis of input_shape and prm

def optimize_model(in_shape, out_shape, prm):
    in_channels = get_best_channels(in_shape, prm)[0]
    total_params = 500000
    in_shape = (in_shape[0], in_channels, in_shape[2], in_shape[3])
    self_params = count_params(Net(in_shape, out_shape, prm, torch.device('cpu')))
    params_left = total_params - self_params

    # Design a single-stage architecture with the target parameter count
    academic_design = False  # this is an edge model; avoid academic tricks
    layers = []
    for _ in range(2):  # example: 2 blocks; adjust for your design
        layers.extend([
            nn.Conv2d(in_channels, in_channels * 2, kernel_size=3, padding=1),
            nn.BatchNorm2d(in_channels * 2),
            nn.ReLU(inplace=True)
        ])
        in_channels *= 2
        layers.append(nn.MaxPool2d(kernel_size=2, stride=2))
        params_left -= count_params(nn.Sequential(*layers))

    if params_left > 0:  # add a classifier to target exactly total_params
        layers.extend([
            nn.AdaptiveAvgPool2d((6, 6)),
            nn.Flatten(),
            nn.Linear(in_channels * 6 * 6, in_channels * 6 * 6),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.5)
        ])
        layers.append(nn.Linear(in_channels * 6 * 6, out_shape[0]))
        layers = [layer for layer in layers if isinstance(layer, nn.Module)]
        final_params = count_params(nn.Sequential(*layers))
        if final_params > total_params:  # adjust last layer's output channels
            final_out_channels = int((total_params - self_params) / (6 * 6 * 6))
            layers[-1] = nn.Linear(in_channels * 6 * 6, final_out_channels * 6 * 6)
        final_model = Net(in_shape, out_shape, prm, torch.device('cpu'))
        final_model.features = nn.Sequential(*layers)
        final_model.num_classes = out_shape[0]
        final_model.classifier = nn.Sequential(
            nn.Dropout(p=0.5),
            final_model.features[-1],
            nn.ReLU(inplace=True),
            nn.Linear(final_out_channels * 6 * 6, out_shape[0])
        )
        final_params = count_params(final_model)
        if final_params > total_params:  # adjust last layer's output channels
            final_out_channels = int((total_params - self_params) / (6 * 6 * 6))
            final_model.features[-1] = nn.Linear(in_channels * 6 * 6, final_out_channels * 6 * 6)
            final_model.classifier = nn.Sequential(
                nn.Dropout(p=0.5),
                final_model.features[-1],
                nn.ReLU(inplace=True),
                nn.Linear(final_out_channels * 6 * 6, out_shape[0])
            )
        return final_model
    return Net(in_shape, out_shape, prm, torch.device('cpu'))