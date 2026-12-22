import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # adheres to the override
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
        )
        
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Sequential(
            nn.Dropout(p=0.2),
            nn.Linear(64 * 6 * 6, 1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, self.num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.avgpool(x)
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
            inputs = inputs.to(self.device)
            labels = labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()


def build_model(train_data, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    in_shape = next(iter(train_data))[0].shape
    model = Net(in_shape, out_shape=(10,), prm=prm, device=device)
    return model

def check_shape_after_forward(in_shape):
    prm = {'lr': 0.01, 'momentum': 0.9}
    model = Net(in_shape, out_shape=(10,), prm=prm, device=torch.device('cpu'))
    dummy_input = torch.randn(*in_shape)
    try:
        out_shape = model(dummy_input).shape
    except RuntimeError as e:
        raise ValueError(f"Failed to run model with given input shape: {e}")
    return out_shape

def increased_shape(in_shape):
    # Increase height and width by 2% to meet edge-friendly latency requirement
    return (
        in_shape[0],
        in_shape[1],
        round(in_shape[2] * 1.02),
        round(in_shape[3] * 1.02)
    )

def get_best_channels(in_shape, channels_candidates, prm):
    out_shape = None
    for channels in channels_candidates:
        new_in_shape = (channels,) + in_shape[2:]
        try:
            out_shape = check_shape_after_forward(new_in_shape)
            prm['channels'] = channels
        except ValueError:
            continue
        if out_shape[1] * out_shape[2] * out_shape[3] <= 500000:
            return channels
    return None

def design_model(in_shape, out_shape, prm):
    prm['lr'] = 0.01
    prm['momentum'] = 0.9
    
    channels_candidates = [32, 64, 96, 128, 160, 192, 224]
    prm['channels'] = get_best_channels(in_shape, channels_candidates, prm)
    prm['input_size'] = increased_shape(in_shape)
    
    try:
        model = build_model(None, prm)
        prm['channels'] = model.in_channels
    except RuntimeError:
        raise RuntimeError("Failed to build the model with the given channels count.")
    
    return model, prm, check_shape_after_forward(in_shape)