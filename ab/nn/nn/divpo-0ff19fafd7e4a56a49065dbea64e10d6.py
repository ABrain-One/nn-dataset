import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W) — DO NOT hardcode
        self.num_classes = out_shape[0]  # number of target classes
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
            nn.BatchNorm1d(512),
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

def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def train_setup(model, prm):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.train_setup(prm)
    model.to(device)
    return model, device

def get_input_shape(dataset):
    # Use dataset[0][0] for the first sample's input shape
    # For CIFAR-10, this will be (3, 32, 32) channels-first (C, H, W)
    return dataset[0][0].shape

def design_model(in_shape, out_shape, prm):
    total_params = 500000
    in_channels = in_shape[1]  # channels-first (C, H, W)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    try:
        # Attempt to find a parameter set that fits within the budget
        best_loss = float('inf')
        best_model = None
        for dropout_ratio in [0.2, 0.3, 0.4]:
            for weight_decay in [0.0, 0.0005]:
                for momentum in [0.85, 0.9, 0.95]:
                    for lr in [0.01, 0.001]:
                        prm = {'lr': lr, 'momentum': momentum, 'weight_decay': weight_decay, 'dropout': dropout_ratio}
                        model = Net(in_shape, out_shape, prm, device)
                        model_params = count_params(model)
                        if model_params <= total_params:
                            # Evaluate the model on a small dummy dataset to estimate early training loss
                            dummy_dataset = torch.utils.data.TensorDataset(
                                torch.randn(10, in_channels, 32, 32),
                                torch.zeros(10, dtype=torch.long)
                            )
                            train_data = torch.utils.data.DataLoader(dummy_dataset, batch_size=32, shuffle=False)
                            model, device = train_setup(model, prm)
                            try:
                                model.learn(train_data)
                                loss = sum(p.grad.data.norm() for p in model.parameters() if p.grad is not None)
                                if loss < best_loss:
                                    best_loss = loss
                                    best_model = model
                            except RuntimeError:
                                continue  # Skip if the model fails to train
        return best_model
    except RuntimeError:
        # If an exception occurs, return a simple model that fits within the params budget
        return Net(in_shape, out_shape, prm={}, device=device)