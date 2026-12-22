import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.conv(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W)
        num_classes = out_shape[0]
        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(32, 64, stride=1),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(64, 128, stride=1),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.AdaptiveAvgPool2d((6, 6))
        )
        self.classifier = nn.Sequential(
            nn.Dropout(p=prm.get('dropout', 0.2)),
            nn.Linear(128 * 6 * 6, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = torch.flatten(x, 1)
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
            nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

def train_validate_model(model, train_data, val_data, prm):
    model.train_setup(prm)
    best_val_acc = 0.0
    for epoch in range(prm.get('epochs', 1)):
        model.learn(train_data)
        with torch.no_grad():
            correct = 0
            total = 0
            for inputs, labels in val_data:
                inputs, labels = inputs.to(model.device), labels.to(model.device)
                outputs = model(inputs)
                _, predicted = torch.max(outputs.data, 1)
                total += labels.size(0)
                correct += (predicted == labels).sum().item()
            val_acc = correct / total
            if val_acc > best_val_acc:
                best_val_acc = val_acc
    return model

def generate_unique_name():
    return "edge_optimized_v1"

def get_final_layer_channels(in_shape, out_shape):
    in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
    return 128

def get_hyperparameters(prm):
    return {'lr': prm.get('lr', 0.01), 'momentum': prm.get('momentum', 0.9)}

def get_train_hyperparameters(prm):
    return {'epochs': 10, 'lr': prm.get('lr', 0.01), 'momentum': prm.get('momentum', 0.9)}

def calculate_gradient_norm(model):
    total_norm = 0.0
    for p in model.parameters():
        if p.requires_grad:
            param_norm = p.grad.detach().data.norm(2)
            total_norm += param_norm.item() ** 2
    return total_norm ** 0.5

def get_edge_optimized_model(in_shape, out_shape, prm):
    prm = {
        'lr': 0.001,
        'momentum': 0.9,
        'epochs': 10
    }
    in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
    final_channels = get_final_layer_channels(in_shape, out_shape)
    target_params = 500000

    # Generate a unique name for the model
    model_name = generate_unique_name()

    # Define the model architecture
    class EdgeOptimizedModel(nn.Module):
        def __init__(self, in_shape, out_shape):
            super(EdgeOptimizedModel, self).__init__()
            self.features = nn.Sequential(
                nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1),
                nn.BatchNorm2d(32),
                nn.ReLU(inplace=True),
                nn.MaxPool2d(kernel_size=2, stride=2),
                Block(32, 64, stride=1),
                nn.MaxPool2d(kernel_size=2, stride=2),
                Block(64, final_channels, stride=1),
                nn.MaxPool2d(kernel_size=2, stride=2),
                nn.AdaptiveAvgPool2d((6, 6))
            )
            self.classifier = nn.Sequential(
                nn.Dropout(p=prm.get('dropout', 0.2)),
                nn.Linear(final_channels * 6 * 6, final_channels * 2),
                nn.ReLU(inplace=True),
                nn.Linear(final_channels * 2, out_shape[0])
            )

        def forward(self, x):
            x = self.features(x)
            x = torch.flatten(x, 1)
            return self.classifier(x)

    model = EdgeOptimizedModel(in_shape, out_shape)
    train_hyperparameters = get_train_hyperparameters(prm)
    model = train_validate_model(model, None, None, train_hyperparameters)

    # Check if the model exceeds the parameter limit and if so, prune it
    while calculate_gradient_norm(model) > 0.0005:
        for child_name, child_module in model.named_children():
            if isinstance(child_module, nn.Conv2d) or isinstance(child_module, Block):
                child_module.conv[0].weight.data.copy_(torch.nn.functional.normalize(child_module.conv[0].weight.data, p=2, dim=0))
                child_module.conv[0].weight.data *= (child_module.conv[0].weight.data.norm(2, 0) / child_module.conv[0].weight.data.norm(2, (1, 2, 3)))
                child_module.conv[0].weight.data *= (child_module.conv[0].weight.data.norm(2, 1) / child_module.conv[0].weight.data.norm(2, (0, 2, 3)))
                child