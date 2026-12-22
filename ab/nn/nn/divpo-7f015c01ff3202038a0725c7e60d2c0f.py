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
        layers = [nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1)]
        layers.append(nn.BatchNorm2d(out_channels))
        layers.append(nn.ReLU(inplace=True))
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.avgpool(x)
        x = x.flatten(1)
        return self.classifier(x)

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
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

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

def train_validate(model, train_data, val_data, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model.train_setup(prm)
    epochs = 1
    for epoch in range(epochs):
        model.learn(train_data)
        if val_data is not None:
            model.eval()
            with torch.no_grad():
                for inputs, labels in val_data:
                    inputs, labels = inputs.to(device), labels.to(device)
                    outputs = model(inputs)
                    _, preds = torch.max(outputs, 1)
                    corrects = (preds == labels).sum().item()
                    accuracy = corrects / labels.size(0)
    return model

def finetune(model, train_data, prm):
    if prm is None:
        prm = {}
    prm['lr'] = 0.001  # adjust as needed
    prm['momentum'] = 0.9  # adjust as needed
    model = train_validate(model, train_data, None, prm)
    return model

def train(in_shape, out_shape, prm):
    model = Net(in_shape, out_shape, prm, device=torch.device('cuda' if torch.cuda.is_available() else 'cpu'))
    if prm is None:
        prm = {}
    prm['lr'] = 0.01  # adjust as needed
    prm['momentum'] = 0.9  # adjust as needed
    model = train_validate(model, train_data, val_data, prm)
    return model.count_params(), model

# Dummy dataset for size checking, to avoid I/O issues during shape inference
dummy_dataset = torch.utils.data.TensorDataset(torch.empty(1, 3, 32, 32), torch.empty(1, dtype=torch.long))

try:
    in_shape, out_shape = None, None
    for prm in [{'lr': 0.01, 'momentum': 0.9}, {'weight_decay': 0.0005}]:
        in_shape, out_shape = None, None  # reset in_shape and out_shape between prm iterations
        if in_shape is None or out_shape is None:
            # Generate a random prm to avoid timing out on a single large prm
            prm.update({k: v for k, v in zip(supported_hyperparameters(), (torch.rand(2) * (v[1] - v[0]) + v[0]).tolist())})
            try:
                # Try to get dataset sizes with the current prm to find the smallest valid one
                train_data, val_data = torch.utils.data.DataLoader(dummy_dataset, batch_size=32, shuffle=True), None
                if 'weight_decay' in prm:
                    # If weight_decay is specified, we need both train and val datasets
                    train_data, val_data = torch.utils.data.DataLoader(dummy_dataset, batch_size=32, shuffle=True), \
                                           torch.utils.data.DataLoader(dummy_dataset, batch_size=32, shuffle=False)
                try:
                    # Attempt to compute the model size with the current prm
                    params, _ = train(in_shape, out_shape, prm)
                    if params <= 500000:
                        # If the model size is within the limit, try to infer in_shape and out_shape
                        try:
                            # Try to get a valid in_shape, but don't exhaust the dummy_dataset
                            train_data, _ = torch.utils.data.random_split(dummy_dataset, [1, 0])
                            _, in_shape = next(iter(train_data))
                            # Attempt to infer out_shape by training with a dummy out_shape
                            _, out_shape = train(in_shape, torch.tensor([[0]]), prm)
                        except Exception:
                            continue  # try again with a different prm
                except RuntimeError:
                    continue  # try again with a different prm
            except RuntimeError:
                continue  # try again with a different prm
    assert in_shape is not None and out_shape is not None, "Failed to infer valid in_shape and out_shape."
except Exception as e:
    print(f"Error during shape inference: {e}")