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
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer1 = self.make_layer(32, 32, 3, 1)
        self.layer2 = self.make_layer(32, 64, 3, 2)
        self.layer3 = self.make_layer(64, 128, 3, 2)
        self.avg_pool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(128 * 6 * 6, num_classes)

    def make_layer(self, in_channels, out_channels, blocks, stride):
        layers = [nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1),
                  nn.BatchNorm2d(out_channels),
                  nn.ReLU(inplace=True)]
        for _ in range(1, blocks):
            layers += [nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1),
                       nn.BatchNorm2d(out_channels),
                       nn.ReLU(inplace=True)]
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.avg_pool(x)
        x = x.view(x.size(0), -1)
        x = self.classifier(x)
        return x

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
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

def train_setup(net, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    net.train_setup(prm)
    net.to(device)
    return net, device

def get_input_shape(dataset):
    # Use dataset[0][0] to get the first image's shape (C, H, W)
    return dataset[0][0].shape

def learn(net, train_data):
    net.learn(train_data)

def count_params(net):
    return net.count_params()

def closest_shape(ratio):
    # Find the closest (channels, width) tuple to ratio (width/channels)
    # Use the smallest width that scales to at least 32 channels
    # The scaling factor should be an integer (e.g., 100, 128, 130)
    # The ratio should be the width / channels
    width = 32
    while width < 150:
        channels = round(width / ratio)
        if channels >= 32:
            return (channels, width)
        width += 1
    return (32, 32 * 16)  # default to 16:1 ratio if no better option

def ideal_shape(prm, ratio=100):
    # Calculate the ideal input shape (channels, width) for the target ratio
    # Use prm['dataset'] to get the dataset object for the target shape
    # The ratio should be width / channels
    # The resulting width should be as close as possible to the target ratio
    target_shape = closest_shape(ratio)
    in_channels, in_width = target_shape
    return (in_channels, in_width, in_width)  # (C, H, W) format

def create_model(in_shape, out_shape, prm):
    # in_shape is (C, H, W) channels-first
    # out_shape is (num_classes,)
    # prm includes 'dataset' and all training hyperparameters
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    ideal_shape = ideal_shape(prm, ratio=100)
    try:
        model = Net(in_shape, out_shape, prm, device)
        assert model.count_params() <= 500000
    except AssertionError:
        ideal_shape = ideal_shape(prm, ratio=99)  # try a smaller ratio if the above fails
        model = Net(in_shape, out_shape, prm, device)
    return model

def evaluate_model(model, prm, device):
    if model is None:
        in_shape = (3, 32, 32)  # dummy shape; we'll override it ASAP
    else:
        in_shape = model.stem[0].in_channels
        in_shape = (in_shape, 32, 32)  # (C, H, W) channels-first
    prm = {
        'lr': 0.01,
        'momentum': 0.9,
        **prm
    }
    model = create_model(in_shape, out_shape, prm)
    train_data = torch.utils.data.DataLoader(prm['dataset'], batch_size=32, shuffle=False)
    model, device = train_setup(model, prm)
    learn(model, train_data)
    return model.count_params()