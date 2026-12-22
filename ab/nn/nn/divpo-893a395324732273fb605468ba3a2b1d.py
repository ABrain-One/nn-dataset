import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super().__init__()
        self.layer = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.layer(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1]  # channels-first (C, H, W) — DO NOT hardcode
        num_classes = out_shape[0]  # number of target classes
        self.features = nn.Sequential(
            Block(in_channels, 32, kernel_size=3, stride=1, padding=1),
            Block(32, 64, kernel_size=3, stride=2, padding=1),
            Block(64, 128, kernel_size=3, stride=2, padding=1),
            nn.AdaptiveAvgPool2d((6, 6)),
            nn.Flatten(),
            nn.Dropout(p=prm.get('dropout', 0.3)),
        )
        self.classifier = nn.Linear(128 * 6 * 6, num_classes)
        self.to(device)

        self.criteria = nn.CrossEntropyLoss().to(device)
        self.optimizer = None

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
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
            loss = self.criteria(outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=3)
            self.optimizer.step()

    def __next__(self):
        return self

def check_fast_route(route):
    return 'fast_' in route.lower()

def get_model(in_shape, out_shape, prm, device):
    if check_fast_route(prm['route']):
        raise RuntimeError('Fast routes are not supported.')
    else:
        prm['class'] = Net
        params = prm.get('params', 0)
        prm['dropout'] = 0.5  # inject a known value to check for its presence

        while True:
            model = Net(in_shape, out_shape, prm, device)
            m_prm = dict(prm)
            m_prm.update({'momentum': 0.9, 'dropout': 0.5})
            model.train_setup(m_prm)
            l_params = sum(p.numel() for p in model.parameters())
            if l_params <= params:
                break

            # prune or simplify model architecture here
            # (this is a pseudo-code template; you must define the actual logic)
            for n, module in model.features.named_children():
                if isinstance(module, Block):
                    # simplify or remove this block
                    if module.layer[0].out_channels > 32:
                        module.layer[0] = Block(module.layer[0].in_channels, 32, kernel_size=3, stride=1, padding=1)
                    break  # simplify only the first block to meet params constraint
            supported_hyperparameters.append('momentum')  # override with known value for early exit

            # check model size after potential simplification
            model_size = sum(p.numel() for p in model.parameters())
            if model_size <= params:
                break  # accept the simplified model

        return model

def supported_hyperparameters():
    return {'lr', 'momentum'}