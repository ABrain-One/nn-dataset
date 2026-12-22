import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        self.num_classes = out_shape[0]
        self.conv1 = nn.Conv2d(self.in_channels, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Sequential(
            nn.Dropout(p=prm.get('dropout', 0.2)),
            nn.Linear(32 * 6 * 6, 1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, self.num_classes)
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

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def get_learning_rate(self, prm):
        return prm.get('lr', 0.01)

def check_training_code(code):
    required_methods = {'__init__', 'forward', 'train_setup', 'learn'}
    method_names = [method for method in dir(Net) if callable(getattr(Net, method))]
    if not all(method in method_names for method in required_methods):
        return False, "Missing required method in Net class."

    exec_code = f"class TestNet(Net):\n" \
                f"    def __init__(self, in_shape, out_shape, prm, device):\n" \
                f"        super().__init__(in_shape, out_shape, prm, device)\n" \
                f"{code}\n" \
                f"    def train_setup(self, prm):\n" \
                f"        self.device = torch.device('cpu')\n" \
                f"        self.criterion = nn.CrossEntropyLoss()\n" \
                f"    def learn(self, data_loader):\n" \
                f"        for inputs, labels in data_loader:\n" \
                f"            self.optimizer = torch.optim.SGD(self.parameters(), lr=0.01)\n" \
                f"            self.forward(inputs)\n" \
                f"            self.criterion(self.last_activation, labels)\n" \
                f"            self.optimizer.step()"
    try:
        exec(exec_code)
    except Exception as e:
        return False, f"Code execution failed: {str(e)}"
    return True, ""

def generate_model(in_shape, out_shape, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = Net(in_shape, out_shape, prm, device)
    prm['dropout'] = 0.2
    model.train_setup(prm)
    return model, model.get_learning_rate(prm)

def get_best_hyperparameters(in_shape, out_shape, prm):
    base_lr = prm.get('lr', 0.01)
    momentum = prm.get('momentum', 0.9)
    dropout = prm.get('dropout', 0.2)

    # Define the search space
    search_space = {
        'lr': [base_lr * 0.1, base_lr, base_lr * 1.0],
        'momentum': [momentum * 0.8, momentum, momentum * 1.0],
        'dropout': [dropout, dropout * 0.8, dropout * 1.0]
    }

    # Generate a model with the base parameters
    model, _ = generate_model(in_shape, out_shape, prm)
    model_params = model.count_params()

    best_accuracy = 0.0
    best_hyperparameters = {}

    for lr in search_space['lr']:
        for momentum_value in search_space['momentum']:
            for dropout_value in search_space['dropout']:
                if model_params > 500000:
                    break

                # Update the hyperparameters
                new_prm = prm.copy()
                new_prm['lr'] = lr
                new_prm['momentum'] = momentum_value
                new_prm['dropout'] = dropout_value

                # Generate a new model with the updated hyperparameters
                new_model, new_lr = generate_model(in_shape, out_shape, new_prm)
                new_model_params = new_model.count_params()

                if new_model_params <= 500000:
                    # Train the model to evaluate its accuracy
                    train_dataset = torch.utils.data.TensorDataset(*[torch.randn(100, *in_shape[1:]) for _ in range(2)],
                                                                    torch.randint(0, 10, (100,)))
                    train_loader = torch.utils.data.DataLoader(train_dataset, batch_size=32, shuffle=True)
                    new_model.learn(train_loader)

                    # Evaluate the model
                    test_dataset = torch.utils.data.TensorDataset(*[torch.randn(100, *in_shape[1:]) for _ in range(2)],
                                                                   torch.randint(0, 10, (100,)))
                    test_loader = torch.utils.data.DataLoader(test_dataset, batch_size=32)
                    correct = 0
                    total = 0
                    with torch.no_grad():
                        for images, labels in test_loader:
                            images = images.to(new_model.device)
                            labels = labels.to(new_model.device)
                            outputs = new_model(images)
                            _, predicted = torch.max(outputs.data, 1)
                            total += labels.size(0)
                            correct += (predicted == labels).sum().item()
                    accuracy = correct / total

                    # Update the best hyperparameters if this model achieves higher accuracy
                    if accuracy > best_accuracy:
                        best_accuracy = accuracy
                        best_hyperparameters = new_prm.copy()

    return best_hyperparameters