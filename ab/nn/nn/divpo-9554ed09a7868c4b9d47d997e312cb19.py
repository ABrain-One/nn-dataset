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
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Sequential(
            nn.Dropout(p=prm.get('dropout', 0.2)),
            nn.Linear(32 * 6 * 6, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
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

    def summary(self):
        return str(self)

    def get_parameters(self):
        return self.parameters()

    def to(self, device):
        super().to(device)
        for layer in self.children():
            layer.to(device)
        return self

def count_parameters(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def get_input_resolution(in_shape, height, width):
    _, _, input_height, input_width = in_shape
    return (input_height, input_width)

def get_out_channels(model, height, width):
    batch_size = 1
    input_shape = (batch_size, 3, height, width)
    dummy_input = torch.randn(*input_shape)
    output = model(dummy_input)
    return output.shape[1]

def check_resolution(in_shape, height, width, model):
    _, _, input_height, input_width = in_shape
    if input_height % 32 != 0 or input_width % 32 != 0:
        target_height = (input_height // 32 + 1) * 32
        target_width = (input_width // 32 + 1) * 32
        model = nn.Sequential(
            model,
            nn.AdaptiveAvgPool2d((target_height, target_width))
        )
        return in_shape, height, width, model
    return in_shape, height, width, model

def train_setup(model, prm, device):
    model.train_setup(prm)
    return model

def get_learning_rate(model):
    return model.optimizer.param_groups[0]['lr']

def get_momentum(model):
    return model.optimizer.param_groups[0]['momentum']

def get_model_size(model):
    return sum(p.numel() for p in model.parameters())

def evaluate_model(model, data_loader, device):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for inputs, labels in data_loader:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    return correct / total

def generate_unique_name():
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    return f"model_cifar10_{timestamp}"

def save_model(model, path):
    torch.save(model.state_dict(), path)

def create_model(in_shape, out_shape, prm, device):
    model = Net(in_shape, out_shape, prm, device)
    model_size = get_model_size(model)
    if model_size > 500000:
        raise ValueError(f"Total model size exceeds limit: {model_size}")
    return model

def run(prm):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    in_shape = (3, 32, 32)  # channels-first C x H x W
    out_shape = (10,)
    model = create_model(in_shape, out_shape, prm, device)
    model_name = generate_unique_name()
    try:
        train_data, test_data = load_data(prm)
        model = train_setup(model, prm, device)
        train_loader = torch.utils.data.DataLoader(train_data, batch_size=prm.get('batch_size', 32), shuffle=True)
        test_loader = torch.utils.data.DataLoader(test_data, batch_size=32, shuffle=False)
        for epoch in range(prm.get('epochs', 10)):
            train_accuracy = evaluate_model(model, train_loader, device)
            test_accuracy = evaluate_model(model, test_loader, device)
            print(f"Epoch {epoch+1}/{prm.get('epochs', 10)}: Train Accuracy = {train_accuracy * 100:.2f}%, Test Accuracy = {test_accuracy * 100:.2f}%")
        save_path = f"{model_name}.pth"
        save_model(model, save_path)
        print(f"Model saved to {save_path}")
    except Exception as e:
        print(f"Training failed: {e}")

if __name__ == "__main__":
    prm = {"lr": 0.01, "momentum": 0.9, "batch_size": 32, "epochs": 10}
    run(prm)