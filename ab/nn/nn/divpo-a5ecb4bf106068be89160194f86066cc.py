import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W)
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
            nn.Dropout(p=prm.get('dropout', 0.2)),
            nn.Linear(64 * 6 * 6, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, self.num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = torch.flatten(x, 1)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = nn.CrossEntropyLoss().to(self.device)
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
            loss = self.criteria(outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

def train_loop(model, train_data, val_data, prm):
    model.train_setup(prm)
    for epoch in range(prm.get('epochs', 1)):
        model.learn(train_data)
        if val_data is not None:
            model.eval()
            with torch.no_grad():
                for inputs, labels in val_data:
                    inputs, labels = inputs.to(model.device), labels.to(model.device)
                    outputs = model(inputs)
                    _, predicted = torch.max(outputs.data, 1)
                    correct = (predicted == labels).sum().item()
                    val_acc = correct / labels.size(0)
        print(f'Epoch {epoch + 1}, Validation Accuracy: {val_acc * 100:.2f}%')
    return model

def learn_and_infer(model, train_data, test_data, prm):
    train_loop(model, train_data, None, prm)
    model.eval()
    with torch.no_grad():
        for data, _ in test_data:
            data = data.to(model.device)
            outputs = model(data)
            _, predicted = torch.max(outputs.data, 1)
    return predicted

def get_unique_dict():
    return {
        'lr': [0.01, 0.001],
        'momentum': [0.9, 0.8],
        'epochs': [10, 15],
        'dropout': [0.2, 0.3],
        'weight_decay': [0.0005, 0.001]
    }

def run(in_shape, out_shape, prm, train_data, val_data, test_data):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = Net(in_shape, out_shape, prm, device)
    if model.count_params() > 500000:  # prune if too large
        model = prune_model_to_size(model, 500000, in_shape, out_shape, prm, device)
    train_loop(model, train_data, val_data, prm)
    return learn_and_infer(model, train_data, test_data, prm)

def prune_model_to_size(model, target_params, in_shape, out_shape, prm, device):
    original_params = model.count_params()
    current_params = original_params
    candidate_prm = {}

    for name, value in get_unique_dict().items():
        if name in supported_hyperparameters():
            for v in value:
                candidate_prm[name] = v
                new_params = original_params

                if name in ['dropout', 'weight_decay'] and not model.features._get_name().endswith('Dropout'):
                    continue

                if name == 'epochs':
                    new_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
                else:
                    tmp_model = model.clone()
                    tmp_model.train_setup(candidate_prm)
                    new_params = tmp_model.count_params()

                if new_params < target_params:
                    current_params = new_params
                    if current_params <= target_params:
                        break

    candidate_prm['epochs'] = 5  # ensure fast convergence for pruning
    return Net(in_shape, out_shape, candidate_prm, device)