import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W)
        num_classes = out_shape[0]
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer1 = self.make_layer(32, 32, 2, 1)
        self.layer2 = self.make_layer(32, 64, 2, 2)
        self.layer3 = self.make_layer(64, 128, 2, 2)
        self.avg_pool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(128 * 6 * 6, num_classes)

    def make_layer(self, in_channels, out_channels, blocks, stride):
        layers = [nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1)]
        layers += [nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True)]
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.avg_pool(x)
        x = x.view(x.size(0), -1)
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
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            self.optimizer.step()

def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def get_best_channels(layer_group):
    best_params = 500000
    best_channels = None
    for in_channels in [16, 32, 64, 128]:
        model = Net(in_shape=(in_channels, 32, 32), out_shape=(10,), prm={}, device='cpu')
        params = count_params(model)
        if params <= best_params:
            best_params = params
            best_channels = in_channels
    return best_channels

def study_dataset(dataset, num_samples=100):
    # This function simulates a few forward passes to understand the input shape.
    # It does not require training on the dataset—just getting a single batch is sufficient.
    dataloader = torch.utils.data.DataLoader(dataset, batch_size=1, shuffle=False)
    for inputs, _ in iter(dataloader):
        in_shape = inputs.shape
        return in_shape
    raise Exception("No data after one pass!")

def generate_model(in_shape, out_shape, prm):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    best_in_channels = get_best_channels(None)
    in_shape = (best_in_channels, 32, 32)  # override with discovered channels
    model = Net(in_shape, out_shape, prm, device)
    return model

def get_input_shape():
    # Simulate CIFAR-10 loading to get a single batch
    dummy_dataset = torch.utils.data.TensorDataset(torch.empty(1, 3, 32, 32), torch.empty(1))
    return study_dataset(dummy_dataset, num_samples=1)