import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # Derive input channels
        self.in_size = (32, 32)  # Channel-first (C, H, W) -> (H, W)
        self.num_classes = out_shape[0]
        self.learning_rate = prm.get('lr', 0.01)
        self.momentum = prm.get('momentum', 0.9)
        self.dropout_rate = prm.get('dropout', 0.3)

        self.features = nn.Sequential(
            nn.Conv2d(self.in_channels, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout(p=self.dropout_rate),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2),
            nn.Dropout(p=self.dropout_rate),
        )
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((6, 6)),
            nn.Flatten(),
            nn.Linear(64 * 6 * 6, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=self.dropout_rate),
            nn.Linear(512, self.num_classes)
        )

        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=self.learning_rate,
            momentum=self.momentum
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

def train_dataset(prm):
    return torch.rand(2, 3, 32, 32)  # Random batch of (C, H, W) images

def get_input_shape(prm):
    # Use in_shape format (C, H, W) for compatibility with later code
    return (3, 32, 32)

def evaluate(model, prm, device):
    criterion = nn.CrossEntropyLoss().to(device)
    model.to(device)
    model.eval()
    dummy_input = torch.rand(1, *get_input_shape(prm)).to(device)
    device_model = torch.jit.trace(model, dummy_input)
    scores = torch.empty(10)
    for i in range(10):
        device_model.eval()
        target = torch.full((1,), i, dtype=torch.long).to(device)
        output = device_model(dummy_input)
        loss = criterion(output, target)
        scores[i] = -loss.item()  # For compatibility with PyTorch's internal eval
    return scores.argsort(descending=True)

def run(prm):
    prm = {k: prm.get(k, None) for k in ['lr', 'momentum', 'weight_decay']}
    device = torch.device('cpu')
    in_shape = get_input_shape(prm)
    model = Net(in_shape, out_shape=(10,), prm=prm, device=device)
    model.train_setup(prm)
    train_data = train_dataset(prm)
    model.learn(train_data)
    return evaluate(model, prm, device)