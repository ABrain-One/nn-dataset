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
        
        self._initialize_weights()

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
            weight_decay=prm.get('weight_decay', 0.0)
        )

    def learn(self, train_data):
        self.train()
        for inputs, labels in train_data:
            inputs, labels = inputs.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria(outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, 0, 0.01)
                nn.init.constant_(m.bias, 0)

def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def get_input_shape(in_channels, height, width):
    return (in_channels, height, width)

def train_setup(model, prm):
    model.train_setup(prm)

def get_learning_rate(model):
    return model.learning_rate

def model(in_shape, out_shape, prm):
    prm = {
        'lr': 0.01,
        'momentum': 0.9,
        **{k: v for k, v in prm.items() if k in supported_hyperparameters()}
    }
    device = torch.device('cpu')
    model = Net(in_shape, out_shape, prm, device)
    prm['lr'] = get_learning_rate(model)
    train_setup(model, prm)
    return model

def supported_hyperparameters():
    return {'lr', 'momentum'}

def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def get_input_shape(C, H, W):
    return (C, H, W)

def get_output_shape(model, num_classes):
    in_channels = 3 if 'rgb' in model.lower() else 1
    in_shape = get_input_shape(in_channels, 32, 32)
    return (num_classes,)

def get_best_channels(channels_options):
    return max(channels_options, key=lambda x: x // 8)

def get_best_layers(layer_options):
    conv_only = [layer for layer in layer_options if isinstance(layer, (nn.Conv2d, nn.MaxPool2d))]
    return max(conv_only, key=lambda x: x.out_channels)

def design_model(in_shape, out_shape, prm):
    prm = {
        'lr': 0.01,
        'momentum': 0.9,
        **{k: v for k, v in prm.items() if k in supported_hyperparameters()}
    }
    input_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
    in_channels = get_best_channels({1, 3, input_channels})
    selected_layers = get_best_layers([
        nn.Conv2d(in_channels, 16, kernel_size=3, padding=1),
        nn.MaxPool2d(kernel_size=2, stride=2),
        nn.Conv2d(16, 32, kernel_size=3, padding=1),
        nn.MaxPool2d(kernel_size=2, stride=2)
    ])
    in_height, in_width = in_shape[-2:]
    in_shape = get_input_shape(in_channels, in_height, in_width)
    model = Net(in_shape, out_shape, prm, torch.device('cpu'))
    model_params = count_params(model)
    assert model_params <= 500000, f"Total parameters: {model_params}"
    return model