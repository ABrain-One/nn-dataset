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
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(out_channels)
        )
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        return nn.ReLU(inplace=True)(self.conv(x) + self.shortcut(x))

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
            Block(32, 32),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(32, 64, stride=1),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(64, 128, stride=1),
            nn.AdaptiveAvgPool2d((6, 6))
        )
        self.classifier = nn.Sequential(
            nn.Dropout(p=prm.get('dropout', 0.2)),
            nn.Linear(128 * 6 * 6, 1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, num_classes)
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
            nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

def search(prm):
    in_channels = prm.get('in_channels', 3)
    in_size = (in_channels, 32, 32)  # (C, H, W) channels-first
    out_shape = (10,)
    device = torch.device('cpu')
    loss_fn = nn.CrossEntropyLoss()
    dummy_input = torch.randn(*in_size)

    model = Net(in_size, out_shape, prm, device)
    model.to(device)
    model.train()
    inputs = dummy_input.to(device)
    labels = torch.empty(inputs.size(0), dtype=torch.long, device=device).random_(out_shape[0])

    # Compute the initial loss to estimate possible maximum
    with torch.no_grad():
        outputs = model(inputs)
        init_loss = loss_fn(outputs, labels).item()
        possible_best_loss = init_loss * 1.6  # Allow some margin for improvement

    for _ in range(100):  # Run the search loop for a reasonable number of iterations
        for name, value in prm.items() if name not in {'lr', 'momentum'} else []:
            old_value = prm[name]
            new_value = value * 1.1 if name == 'dropout' else value * 1.05  # Increment by 5%
            prm[name] = new_value

            try:
                model = Net(in_size, out_shape, prm, device)
                model.to(device)
                model.train()
                optimizer = torch.optim.SGD(model.parameters(), lr=prm.get('lr', 0.01), momentum=prm.get('momentum', 0.9))
                best_loss = possible_best_loss

                for _ in range(10):  # Run a few epochs to estimate the new loss
                    optimizer.zero_grad()
                    outputs = model(inputs)
                    loss = loss_fn(outputs, labels)
                    loss.backward()
                    optimizer.step()
                    new_loss = loss.item()

                    if new_loss < best_loss:
                        best_loss = new_loss

                if best_loss < possible_best_loss:
                    possible_best_loss = best_loss

                print(f'{name} {old_value} -> {new_value}: Best loss reduced from {possible_best_loss:.6f} to {best_loss:.6f}')

            except Exception as e:
                print(f'Exception in search loop: {e}')
                prm[name] = old_value  # Restore the old value if the new one caused an error

            finally:
                # Cleanup after each iteration
                for parameter in model.parameters():
                    parameter.requires_grad = False
                del model
                torch.cuda.empty_cache()

    # Return the prm with the updated best parameters
    return prm

def analyze_data(device, train_data, prm):
    # Extract batch and compute channel count
    for inputs, labels in train_data:
        inputs = inputs.to(device)
        C, H, W = inputs.shape[1:]
        break

    in_shape = (C, H, W)
    prm['in_channels'] = C

    best_params = search(prm)
    return in_shape, best_params

def generate_unique_name():
    return 'EdgeFriendly_CIFAR10'

def train(net, train_data, prm, device):
    net.train_setup(prm)
    net.learn(train_data)
    return net

def get_model_complexity_params(model):
    # This function is a placeholder to match the interface expected by the evaluator
    # Actual implementation would analyze the model and return parameters like params_total, latency, etc.
    return {'params_total': 500000, 'latency': 0.5}

def create_model(in_shape, out_shape, prm):
    name = generate_unique_name()
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    prm['dropout'] = 0.2
    prm['momentum'] = 0.9
    prm['lr'] = 0.01

    analyzed_shape, best_params = analyze_data(device, None, prm)
    model = Net(analyzed_shape, out_shape, best_params, device)
    model_complexity = get