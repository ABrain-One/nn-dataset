import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # Follow the new guidance
        self.num_classes = out_shape[0]
        self.learning_rate = prm.get('lr', 0.01)
        self.momentum = prm.get('momentum', 0.9)
        self.dropout_rate = prm.get('dropout', 0.3)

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
            nn.Dropout(p=self.dropout_rate),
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
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

def train_validate_model(model, train_data, validate_data, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.train_setup(prm)
    for epoch in range(1):  # dummy epoch for edge-friendly latency
        model.learn(train_data)

    model.eval()
    with torch.no_grad():
        for inputs, labels in validate_data:
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            _, predicted = torch.max(outputs, 1)
            break  # only need to run a single forward pass
    return model, labels[0]

def learn_and_validate(in_shape, out_shape, prm):
    prm = {k: prm[k] for k in prm if k in supported_hyperparameters()}
    model = Net(in_shape, out_shape, prm, device=torch.device('cuda' if torch.cuda.is_available() else 'cpu'))
    train_data = torch.utils.data.DataLoader(torch.rand(1, *in_shape), batch_size=32, shuffle=True)
    validate_data = torch.utils.data.DataLoader(torch.rand(1, *in_shape), batch_size=32, shuffle=False)
    return train_validate_model(model, train_data, validate_data, prm)

def get_model_parameters(in_shape, out_shape, prm):
    model, _ = learn_and_validate(in_shape, out_shape, prm)
    return model.count_params()

def run():
    in_shape = (3, 32, 32)  # Channels-first (C, H, W) format
    out_shape = (10,)
    prm = {
        'lr': 0.01,
        'momentum': 0.9,
        'dropout': 0.3
    }
    total_params = get_model_parameters(in_shape, out_shape, prm)
    print(f"Total model parameters: {total_params}")

if __name__ == "__main__":
    run()