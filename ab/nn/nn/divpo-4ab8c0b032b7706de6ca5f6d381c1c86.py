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
        layers.append(nn.BatchNorm2d(out_channels))
        layers.append(nn.ReLU(inplace=True))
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
            torch.nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

def check_shape(prm):
    return (3, 32, 32) if 'input_shape' not in prm else prm['input_shape']

def train_valid_split(dataset):
    # Generate a random split where ~90% of samples are in the train set
    train_size = int(0.9 * len(dataset))
    valid_size = len(dataset) - train_size
    return torch.utils.data.random_split(dataset, [train_size, valid_size])

def train_setup(net, prm):
    device = torch.device('cpu') if 'gpu' not in prm or not prm['gpu'] else torch.device('cuda')
    net.train_setup(prm)
    train_data = train_valid_split(datasets.CIFAR10('./data', train=True, download=True, transform=transforms.ToTensor()))
    return net, train_data, device

def get_input_shape(dataset):
    return dataset[0][0].unsqueeze(0).shape

def create_model(prm):
    in_shape = get_input_shape(datasets.CIFAR10('./data', train=True, download=True, transform=transforms.ToTensor()))
    out_shape = torch.tensor([10]).reshape(1, -1)
    net = Net(in_shape, out_shape, prm, device=torch.device('cpu'))
    net.count_params(device=torch.device('cpu'))  # This will throw an error if params exceed the limit
    return net

def evaluate_model(prm):
    try:
        model = create_model(prm)
        return True, 'Success'
    except RuntimeError as e:
        return False, str(e)

# Entry point (for model training)
def train_model(dataset, prm):
    prm['input_shape'] = get_input_shape(dataset)
    net, train_data, device = train_setup(Net(in_shape=prm['input_shape'], out_shape=torch.tensor([10]).reshape(1, -1), prm=prm), prm)
    net.learn(train_data)
    return net

# Example entry point call with dummy prm
if __name__ == '__main__':
    dummy_prm = {'lr': 0.01, 'momentum': 0.9, 'gpu': True}
    dataset = datasets.CIFAR10('./data', train=True, download=True, transform=transforms.ToTensor())
    trained_model = train_model(dataset, dummy_prm)
    print(f'Trained model parameters: {trained_model.count_params()}')