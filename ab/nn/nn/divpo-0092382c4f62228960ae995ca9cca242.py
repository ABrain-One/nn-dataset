import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W)
        num_classes = out_shape[0]  # number of target classes
        self.learning_rate = prm.get('lr', 0.01)
        self.momentum = prm.get('momentum', 0.9)

        self.features = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.AdaptiveAvgPool2d((6, 6))  # adjust spatial size for efficient feature extraction
        )
        self.classifier = nn.Sequential(
            nn.Dropout(p=prm.get('dropout', 0.2)),
            nn.Linear(64 * 6 * 6, 512),
            nn.BatchNorm1d(512),
            nn.ReLU(inplace=True),
            nn.Linear(512, num_classes)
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
            weight_decay=prm.get('weight_decay', 0.0005)
        )

    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

def train_loop(model, dataloader, device):
    model.train()
    for inputs, labels in dataloader:
        inputs, labels = inputs.to(device), labels.to(device)
        model.optimizer.zero_grad()
        outputs = model(inputs)
        loss = model.criteria[0](outputs, labels)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        model.optimizer.step()

def train_setup(model, prm, device):
    model.learning_rate = prm.get('lr', 0.01)
    model.momentum = prm.get('momentum', 0.9)
    model.weight_decay = prm.get('weight_decay', 0.0005)
    model.to(device)
    model.optimizer = torch.optim.SGD(
        model.parameters(),
        lr=model.learning_rate,
        momentum=model.momentum,
        weight_decay=model.weight_decay
    )
    model.criteria = (nn.CrossEntropyLoss().to(device),)

def get_input_shape(image_size):
    # adhere to channel-first (C, H, W) requirement
    return (3, *image_size) if isinstance(image_size, tuple) else (3, image_size, image_size)

def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def closest_size_pair(size_pair, target_size):
    size_pair = sorted(size_pair)
    return size_pair if sum(size_pair) <= target_size else sorted((size_pair[0], target_size - size_pair[1]))

def get_best_size_pair(input_size, valid_size_pairs, target_size):
    best_diff = float('inf')
    best_pair = None
    for size_pair in valid_size_pairs:
        new_pair = closest_size_pair(size_pair, target_size)
        diff = abs(target_size - sum(new_pair))
        if diff < best_diff:
            best_diff = diff
            best_pair = new_pair
    if best_pair is None:
        raise ValueError(f"No valid size pair can be made close to {target_size} using {valid_size_pairs}")
    return best_pair

def create_model(in_shape, out_shape, prm):
    image_size = closest_size_pair(in_shape[1:3], 32)
    in_shape = get_input_shape(image_size)
    best_pair = get_best_size_pair(in_shape[1], [(32, 32), (64, 64)], 32)
    in_channels, in_height, in_width = best_pair[0]
    device = torch.device('cpu')  # limit to CPU for edge-friendly latency
    model = Net(in_shape, out_shape, prm, device)
    prm['input_size'] = (in_channels, in_height, in_width)
    train_setup(model, prm, device)
    return model

def evaluate_model(model, valid_loader):
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for inputs, labels in valid_loader:
            outputs = model(inputs)
            _, predicted = torch.max(outputs.data, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()
    return correct / total

def define_optimizer(model, prm):
    lr = prm.get('lr', 0.01)
    momentum = prm.get('momentum', 0.9)
    weight_decay = prm.get('weight_decay', 0.0005)
    return torch.optim.SGD(model.parameters(), lr=lr, momentum=momentum, weight_decay=weight_decay)

def define_loss_criterion():
    return nn.CrossEntropyLoss()

def get_model_size(model):
    return sum(p.numel() for p in model.parameters())

def get_model_complexity(model, input_size):
    # This function is a placeholder and should be implemented to calculate the number of multiplications
    # based on the model structure and the input size. It is used to estimate the computational cost of the model.
    return 0  # Placeholder value; actual implementation should calculate the complexity

def train_model(model, train_loader, valid_loader, prm):
    device = next(model.parameters()).device
    optimizer = define_optimizer(model, prm)
    criterion = define_loss_criterion()
    for epoch in range(prm.get('epochs', 1)):
        train_loop(model, train_loader, device)
        accuracy = evaluate_model(model, valid_loader)
        print(f'Epoch {epoch+1}, Validation Accuracy: {accuracy:.4f}')

def get_final_layer_channels(model):
    # This function is a placeholder and should be implemented to return the number of channels in the final layer
    # of the model's classifier (usually for models that output features to be used for spatial tasks).
    return 0  # Placeholder value; actual implementation should return the