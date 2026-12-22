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
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Sequential(
            nn.Dropout(p=0.5),
            nn.Linear(32 * 6 * 6, 4096),
            nn.ReLU(inplace=True),
            nn.Linear(4096, num_classes)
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
            nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

    def get_complexity(self):
        return sum(p.numel() for p in self.parameters())

def configure_optimizers(model, prm):
    optimizer = torch.optim.SGD(
        model.parameters(),
        lr=prm.get('lr', 0.01),
        momentum=prm.get('momentum', 0.9)
    )
    return optimizer

def get_learning_rate(prm):
    return prm.get('lr', 0.01)

def get_momentum(prm):
    return prm.get('momentum', 0.9)

def train_setup(model, prm):
    device = torch.device('cpu')
    model.train_setup(prm)
    model.to(device)
    return model, configure_optimizers(model, prm), get_learning_rate(prm), get_momentum(prm)

def train_loop(model, train_data, prm):
    model, optimizer, lr, momentum = train_setup(model, prm)
    for epoch in range(1, prm.get('epochs', 1) + 1):
        model.learn(train_data)
        if epoch % 10 == 0:
            print(f'Epoch {epoch}: loss={model.criteria[0].item()}')
        if epoch % 50 == 0:
            print(f'Epoch {epoch}: lr={lr.item()}')
            print(f'Epoch {epoch}: momentum={momentum.item()}')
    return model

def validate_model(model, val_data, prm):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for images, labels in val_data:
            outputs = model(images)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    print(f'Accuracy: {100 * correct / total}%')

def prune_weights(model, threshold):
    for param in model.parameters():
        if param.abs().max() > threshold:
            param.clamp_(max=threshold)

def prune_model(model, threshold):
    if threshold <= 0: return model
    model_copy = model.to('cpu')
    for param_name, param in model_copy.named_parameters():
        if param.abs().max() > threshold:
            param.data.clamp_(max=threshold)
    return model_copy

def prune_by_ratio(model, ratio):
    if ratio <= 0: return model
    threshold = 1 / (ratio * 2)
    return prune_model(model, threshold)

def prune_by_percentile(model, percentile):
    if percentile <= 0: return model
    threshold = torch.quantile(torch.cat([param.abs().flatten() for param in model.parameters()]), percentile / 100)
    return prune_model(model, threshold)

def prune_by_magnitude(model, magnitude):
    if magnitude <= 0: return model
    threshold = magnitude * 2
    return prune_model(model, threshold)

def find_best_pruning_threshold(model, test_data, prm):
    best_threshold = 0
    best_accuracy = 0
    thresholds = [0.01, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5]
    for threshold in thresholds:
        pruned_model = prune_model(model, threshold)
        accuracy = validate_model(pruned_model, test_data, prm)
        if accuracy > best_accuracy:
            best_threshold = threshold
            best_accuracy = accuracy
    return best_threshold

def get_optimal_pruning_ratio(model, test_data, prm):
    best_ratio = 0
    best_accuracy = 0
    ratios = [0.01, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5]
    for ratio in ratios:
        pruned_model = prune_by_ratio(model, ratio)
        accuracy = validate_model(pruned_model, test_data, prm)
        if accuracy > best_accuracy:
            best_ratio = ratio
            best_accuracy = accuracy
    return best_ratio

def get_optimal_pruning_percentile(model, test_data, prm):
    best_percentile = 0
    best_accuracy = 0
    percentiles = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
    for percentile in percentiles:
        pruned_model = prune_by_percentile(model, percentile)
        accuracy = validate_model(pruned_model, test_data, prm)
        if accuracy > best_accuracy:
            best_percentile = percentile
            best_accuracy = accuracy
    return best_percentile

def get_optimal_pruning_magnitude(model, test_data, prm):
    best_magnitude = 0
    best_accuracy = 0
    magnitudes = [0.01, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5]
    for magnitude in magnitudes:
        pruned_model = prune_by_magnitude(model, magnitude)
        accuracy = validate_model(pruned_model, test_data, prm)
        if accuracy > best_accuracy:
            best_magnitude = magnitude
            best_accuracy = accuracy
    return best_magnitude

def final_pruning_strategy(model, train_data, test_data, prm):
    # Step 1: Find the best threshold for pruning
    best_threshold = find_best_pruning_threshold(model, test_data, prm)
    
    # Step 2: Find the best pruning ratio