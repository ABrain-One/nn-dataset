import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # Follow the updated guide
        self.num_classes = out_shape[0]
        self.conv1 = nn.Conv2d(self.in_channels, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.layer1 = self.make_layer(32, 32, 2, 1)
        self.layer2 = self.make_layer(32, 64, 2, 2)
        self.layer3 = self.make_layer(64, 128, 2, 2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(128 * 6 * 6, self.num_classes)

    def make_layer(self, in_channels, out_channels, blocks, stride):
        layers = [nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1)]
        layers.append(nn.BatchNorm2d(out_channels))
        layers.append(nn.ReLU(inplace=True))
        return nn.Sequential(*layers)

    def forward(self, x):
        out = self.conv1(x)
        out = self.bn1(out)
        out = nn.functional.relu(out)
        out = nn.functional.max_pool2d(out, kernel_size=2, stride=2)
        out = self.layer1(out)
        out = self.layer2(out)
        out = self.layer3(out)
        out = self.avgpool(out)
        out = out.flatten(1)
        out = self.classifier(out)
        return out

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
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

def train_validate_model(model, train_data, val_data, prm):
    model.train_setup(prm)
    best_acc = 0.0
    for epoch in range(prm.get('epochs', 100)):
        model.learn(train_data)

        model.eval()
        correct = 0
        total = 0
        with torch.no_grad():
            for images, labels in val_data:
                images = images.to(model.device)
                labels = labels.to(model.device)
                outputs = model(images)
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
        accuracy = 100 * correct / total
        print(f'Epoch {epoch + 1}/{prm.get("epochs", 100)}, Val Acc: {accuracy:.2f}%')

        # Save best model
        if accuracy > best_acc:
            best_acc = accuracy
            torch.save(model.state_dict(), 'best_model.pth')
    return best_acc

def analyze_dataset(dataset):
    # Generate a dummy data batch to determine channels, height, and width
    data, _ = next(iter(dataset))
    dummy_in_shape = (1, data.shape[1], data.shape[2], data.shape[3]) if len(data.shape) == 4 else (data.shape[0], data.shape[1], data.shape[2], data.shape[3])
    return dummy_in_shape

def generate_dummy_data(batch_size, channels, height, width):
    # Generate a dummy input to ensure it's compatible with channels-first (C, H, W) format
    return torch.randn(batch_size, channels, height, width)

def train_epoch(model, data_loader, prm):
    model.train()
    for inputs, labels in data_loader:
        inputs = inputs.to(model.device)
        labels = labels.to(model.device)
        model.optimizer.zero_grad()
        outputs = model(inputs)
        loss = model.criteria[0](outputs, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        model.optimizer.step()

def create_model(in_shape, out_shape, prm):
    model = Net(in_shape, out_shape, prm, device=torch.device('cpu'))
    return model

def get_equivalent_channels_first_shape(in_channels, height, width):
    return [in_channels, height, width]

def get_equivalent_channels_last_shape(height, width, in_channels):
    return [height, width, in_channels]

def design_model(in_shape, out_shape, prm):
    prm = {k: v for k, v in prm.items() if k in supported_hyperparameters()}
    in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
    channels_last_shape = get_equivalent_channels_last_shape(in_shape[2], in_shape[3], in_channels)
    dummy_data = generate_dummy_data(1, in_channels, in_shape[2], in_shape[3])
    channels_first_shape = get_equivalent_channels_first_shape(*channels_last_shape)

    try:
        model = create_model(channels_first_shape, out_shape, prm)
        dummy_input = dummy_data.to(model.device)
        torch.jit.trace(model, dummy_input)
    except Exception as e:
        raise ValueError("Failed to create a valid model after one pass.") from e

    train_data = torch.utils.data.DataLoader(torchvision.datasets.CIFAR10(root='./data', train=True, download=True, transform=torchvision.transforms.ToTensor()), batch_size=64, shuffle=True)
    val_data = torch.utils.data.DataLoader(torchvision.datasets.CIFAR10(root='./data', train=False, download=True, transform=torchvision.transforms.ToTensor()), batch_size=64, shuffle=False)
    best_acc = train_validate_model(model, train_data, val_data, prm)

    # Output the number of parameters and the final accuracy
    print(f"Model parameters: {model.count_params()}")
    print(f"Best Validation Accuracy: {best_acc:.2f}%")

    return model.to_torchscript(method='trace').eval()

def supported_hyperparameters():
    return {'lr', 'momentum'}

# Entry point for the model design process
def design_with_given_hyperparameters(in_shape, out_shape, prm):
    return design_model(in_shape, out_shape, prm)