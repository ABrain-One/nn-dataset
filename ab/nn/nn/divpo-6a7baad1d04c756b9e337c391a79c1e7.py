import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1, groups=1):
        super().__init__()
        self.layer = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, groups=groups, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        )

    def forward(self, x):
        return self.layer(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.in_channels = in_shape[1]  # Follow the in_shape convention for channels-first (C, H, W)
        self.num_classes = out_shape[0]
        
        self.features = nn.Sequential(
            nn.Conv2d(self.in_channels, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            
            Block(64, 64),
            nn.MaxPool2d(2, 2),
            
            Block(64, 128, stride=2),
            Block(128, 128),
            nn.MaxPool2d(2, 2),
            
            Block(128, 256, stride=2),
            Block(256, 256),
            nn.MaxPool2d(2, 2),
            
            Block(256, 512, stride=2),
            Block(512, 512),
            nn.AdaptiveAvgPool2d((6, 6)),
            nn.Flatten()
        )
        
        self.classifier = nn.Linear(512 * 6 * 6, self.num_classes)
        
        self.to(device)
        self.criteria = (nn.CrossEntropyLoss().to(device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
            weight_decay=prm.get('weight_decay', 0.0005)
        )

    def forward(self, x):
        x = self.features(x)
        return self.classifier(x)

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=prm.get('momentum', 0.9),
            weight_decay=prm.get('weight_decay', 0.0005)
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
            nn.utils.clip_grad_norm_(self.parameters(), max_norm=3)
            self.optimizer.step()
    
    def __repr__(self):
        return f"{self.__class__.__name__}(params={sum(p.numel() for p in self.parameters() if p.requires_grad)})"

def check_trace_support(module, meta):
    # Dummy input to check forward/backward compatibility
    trace_input = torch.zeros((1,) + tuple(meta['in_shape'][1:]), dtype=torch.float32)
    # Check forward tracing
    try:
        script_module = torch.jit.trace(module, trace_input)
    except Exception as e:
        return f"Forward tracing failed with error: {e}"
    # Check backward tracing (requires a dummy grad_output)
    try:
        script_module.train()
        script_module.zero_grad()
        script_module(trace_input).sum().backward()
    except Exception as e:
        return f"Backward tracing failed with error: {e}"
    return None

def create_model(in_shape, out_shape, prm, device):
    model = Net(in_shape, out_shape, prm, device)
    check_support_error = check_trace_support(model, {'in_shape': in_shape})
    if check_support_error:
        print(check_support_error)
        return None
    return model