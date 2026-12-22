import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # adheres to the IMPORTANT override
        num_classes = out_shape[0]
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.dropout = nn.Dropout(p=prm.get('dropout', 0.2))
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((6, 6)),
            nn.Flatten(),
            nn.Linear(32 * 6 * 6, 512),
            nn.ReLU(inplace=True),
            nn.Dropout(p=prm.get('dropout', 0.5)),
            nn.Linear(512, num_classes)
        )

        self.build(in_shape, out_shape, prm)

        self.to(device)
        self.criteria = nn.CrossEntropyLoss()
        self.optimizer = self.configure_optimizer(prm, self.parameters())

    def build(self, in_shape, out_shape, prm):
        self.features = nn.Sequential(
            self.conv1,
            self.bn1,
            self.relu,
            self.maxpool,
            self.avgpool,
            self.dropout
        )

    def forward(self, x):
        x = self.features(x)
        x = self.classifier(x)
        return x

    def train_setup(self, prm):
        self.criteria = nn.CrossEntropyLoss().to(self.device)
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
            loss = self.criteria(outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

    def configure_optimizer(self, prm, parameters):
        lr = prm.get('lr', 0.01)
        momentum = prm.get('momentum', 0.9)
        return torch.optim.SGD(parameters, lr=lr, momentum=momentum)

    def get_learning_rate(self):
        return self.optimizer.param_groups[0]['lr']

    def summary(self):
        return f'Net (params: {sum(p.numel() for p in self.parameters() if p.requires_grad):d})'

    def get_flops(self, dummy_input):
        # Avoids OOM errors, works for edge-friendly models
        try:
            from ptflops import get_model_complexity_info
            macs, params = get_model_complexity_info(self, (3, 32, 32), as_strings=False, print_per_layer_stat=False)
            return macs
        except Exception as e:
            print(f"Error in get_flops: {e}")
            return 0

    def get_structure(self):
        structure = [("features", self.features), ("classifier", self.classifier)]
        return {(k, v) for k, v in structure if v is not None}