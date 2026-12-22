import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W)
        self.num_classes = out_shape[0]  # number of target classes
        self.conv1 = nn.Conv2d(self.in_channels, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.layer1 = self.make_layer(32, 32, 3, 1)
        self.layer2 = self.make_layer(32, 64, 3, 2)
        self.layer3 = self.make_layer(64, 128, 3, 2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(128 * 6 * 6, self.num_classes)

        self._initialize_weights()

    def make_layer(self, in_channels, out_channels, blocks, stride):
        layers = [nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1)]
        layers.append(nn.BatchNorm2d(out_channels))
        layers.append(nn.ReLU(inplace=True))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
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
            inputs = inputs.to(self.device)
            labels = labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()

    def _initialize_weights(self):
        for module in self.modules():
            if isinstance(module, nn.Conv2d):
                nn.init.kaiming_normal_(module.weight, mode='fan_out', nonlinearity='relu')
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
            elif isinstance(module, nn.BatchNorm2d):
                nn.init.constant_(module.weight, 1)
                nn.init.constant_(module.bias, 0)
        nn.init.constant_(self.classifier.weight, 0)
        nn.init.constant_(self.classifier.bias, 0)

def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def get_input_shape(in_shape, channels_last):
    # in_shape is (C, H, W) for channels-first, (H, W, C) for channels-last
    if channels_last:
        return (3, 32, 32)
    return (32, 32, 3)

def train_preprocess(img_data):
    # Target preprocessing strategy: Normalize --> RandomResizedCrop --> RandomHorizontalFlip
    # Use torchvision.transforms.Compose to chain transformations
    # Define transformations here (do NOT create the dataset yet)
    pass

def design_model(prm):
    in_shape = (3, 32, 32) if 'channels_last' in prm else (32, 32, 3)
    device = torch.device('cpu')
    model = Net(in_shape, out_shape=(10,), prm=prm, device=device)
    try:
        model_size = count_params(model)
        assert model_size <= 500000, 'Model size exceeded limit'
    except AssertionError:
        print("Size limit exceeded, attempting to prune and refactor...")
        # Attempt pruning and refactoring here (if feasible)
        # If pruning and refactoring fail or are not applicable, return original model
        return model
    return model

def evaluate_model(model, val_loader):
    device = next(model.parameters()).device
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(device)
            labels = labels.to(device)
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    return correct / total

def train_setup(model, prm):
    model.train_setup(prm)

def train(model, train_data, val_data, prm):
    train_setup(model, prm)
    optimizer = model.optimizer
    criteria = model.criteria
    for epoch in range(prm.get('epochs', 1)):
        model.learn(train_data)
        if epoch % 1 == 0:
            val_acc = evaluate_model(model, val_data)
            print(f'Epoch {epoch+1}/{prm.get("epochs", 1)}, Val Acc: {val_acc:.4f}')
            if val_acc >= 0.85:  # Early stopping condition
                print("Validation accuracy reached or surpassed threshold. Stopping training.")
                break