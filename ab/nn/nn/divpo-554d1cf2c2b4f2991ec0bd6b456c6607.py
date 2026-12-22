import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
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
            nn.Linear(64 * 6 * 6, 1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, self.num_classes)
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
            momentum=self.momentum,
            weight_decay=prm.get('weight_decay', 0.0)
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

def check_shape_validity(in_shape):
    return len(in_shape) in (3, 4) and isinstance(in_shape[0], int)

def train_setup(net, prm):
    device = torch.device('cpu')
    net.train_setup(prm)
    return net, device

def get_input_shape(dataset):
    # This is the expected input shape for the model
    return (3, 32, 32) if len(dataset[0][0].shape) == 3 else (32, 32, 3)

def learn(net, train_data):
    net.learn(train_data)

def get_final_layer_channels(in_shape):
    if not check_shape_validity(in_shape):
        raise ValueError("Invalid input shape")
    return in_shape[1] if len(in_shape) == 4 else in_shape[0]

def create_model(in_shape, out_shape, prm):
    final_channels = get_final_layer_channels(in_shape)
    total_params = 500000

    model = Net(
        in_shape=in_shape,
        out_shape=out_shape,
        prm=prm,
        device=torch.device('cpu')
    )
    assert count_params(model) <= total_params, "Total parameters exceeded the limit."
    return model

def run():
    prm = {'lr': 0.01, 'momentum': 0.9}
    in_shape = (3, 32, 32)
    out_shape = (10,)
    model = create_model(in_shape, out_shape, prm)
    train_data = [(torch.randn(32, 3, 32, 32), torch.randint(0, 10, (32,))) for _ in range(5)]
    learn(model, train_data)
    print(f"Train accuracy: {model.get_accuracy(train_data) * 100:.2f}%")

if __name__ == "__main__":
    run()