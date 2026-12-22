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
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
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
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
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
            self.optimizer.step()

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

def train_validate_model(model, prm, train_data, val_data):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.train_setup(prm)
    for epoch in range(1, 21):
        model.learn(train_data)
        with torch.no_grad():
            correct = 0
            total = 0
            for images, labels in val_data:
                images, labels = images.to(device), labels.to(device)
                outputs = model(images)
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
            print(f'Epoch {epoch}: Accuracy {correct / total:.4f}')

def synthesize_dataset(in_shape, out_shape):
    prm = {'lr': 0.01, 'momentum': 0.9}
    train_data = torch.utils.data.DataLoader(torch.randn(*in_shape, 1000), batch_size=32, shuffle=True)
    val_data = torch.utils.data.DataLoader(torch.randn(*in_shape, 100), batch_size=32, shuffle=False)
    model = Net(in_shape, out_shape, prm, device='cpu')
    train_validate_model(model, prm, train_data, val_data)
    return model.count_params() <= 500000

def generate_model(in_shape, out_shape):
    try:
        prm = {'lr': 0.01, 'momentum': 0.9}
        model = Net(in_shape, out_shape, prm, device='cpu')
        model_size = model.count_params()
        print(f"Model size: {model_size}")
        return model
    except RuntimeError:
        print("Failed to construct a valid model within the parameter limit.")
        return None

def main():
    in_shape = (3, 32, 32)  # (C, H, W) for CIFAR-10
    out_shape = (10,)
    model = generate_model(in_shape, out_shape)
    if model:
        params_below_limit = synthesize_dataset(in_shape, out_shape)
        print(f"Params below limit: {params_below_limit}")

if __name__ == "__main__":
    main()