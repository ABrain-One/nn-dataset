import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W)
        num_classes = out_shape[0]
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Sequential(
            nn.Dropout(p=prm.get('dropout', 0.2)),
            nn.Linear(32 * 6 * 6, 1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, num_classes)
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
            momentum=prm.get('momentum', 0.9),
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
            nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

    def count_params(self):
        return sum(p.numel() for p in self.parameters() if p.requires_grad)

    def get_complexity(self):
        # Estimate MACs and output size for the average case (6x6 from self.avgpool)
        dummy_input = torch.zeros(1, in_shape[1], 32, 32, device=self.device)
        return self._compute_complexity(dummy_input)

    def _compute_complexity(self, x):
        # Compute MACs and output size for the given input
        total_macs = 0
        output_size = [x.shape[1]]
        for module in self.children():
            x = module(x)
            output_size = [i * o for i, o in zip(output_size, x.shape[2:])]
            if isinstance(module, nn.Conv2d):
                macs = module.in_channels * module.out_channels * module.kernel_size[0] * module.kernel_size[1]
                total_macs += macs * output_size[0]
            elif isinstance(module, nn.Linear):
                macs = module.in_features * module.out_features
                total_macs += macs * output_size[0]
        return total_macs, output_size[0]

def get_train_transforms(rescale, shift):
    return nn.Sequential(
        nn.RandomResizedCrop(size=32, scale=(rescale, rescale), ratio=(0.8, 1.2)),
        nn.RandomHorizontalFlip(),
        nn.RandomApply(nn.ModuleList([
            nn.ColorJitter(brightness=0.4, contrast=0.4, saturation=0.4, hue=0.2)
        ]), p=0.8),
        nn.RandomGrayscale(p=0.2),
        nn.ToTensor(),
        nn.Normalize(mean=0.4914 * shift, std=0.2470 * shift),
    )

def get_test_transforms(shift):
    return nn.Sequential(
        nn.ToTensor(),
        nn.Normalize(mean=0.4914 * shift, std=0.2470 * shift),
    )

def train_setup(prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = Net(in_shape=(3, 32, 32), out_shape=(10,), prm=prm, device=device)
    rescale = 0.8 if 'rescale' not in prm else prm['rescale']
    shift = 0.5 if 'shift' not in prm else prm['shift']
    train_transforms = get_train_transforms(rescale, shift)
    test_transforms = get_test_transforms(shift)
    return model, train_transforms, test_transforms

def get_complexity(model, input_shape):
    dummy_input = torch.randn(1, *input_shape[1:], device=model.device)
    return model._compute_complexity(dummy_input)

def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def validate_prm(prm):
    for key in prm:
        if key not in supported_hyperparameters():
            return False
    return True

def get_learning_rate(prm):
    return prm.get('lr', 0.01)