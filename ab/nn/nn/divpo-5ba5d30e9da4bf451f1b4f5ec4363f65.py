import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, padding=1, stride=1, dropout=0.0):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()
        )

    def forward(self, x):
        return self.block(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # channels-first (C, H, W)
        num_classes = out_shape[0]  # number of target classes
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, padding=1, stride=1),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.layer1 = Block(32, 32, stride=1)
        self.layer2 = Block(32, 64, stride=2, dropout=prm.get('dropout', 0.0))
        self.layer3 = nn.Sequential(
            Block(64, 128, stride=2),
            Block(128, 128, dropout=prm.get('dropout', 0.0))
        )
        self.layer4 = nn.Sequential(
            Block(128, 256, stride=2, dropout=prm.get('dropout', 0.0)),
            nn.AdaptiveAvgPool2d((6, 6))
        )
        self.classifier = nn.Linear(256 * 6 * 6, num_classes)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = x.view(x.size(0), -1)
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
            inputs = inputs.to(self.device)
            labels = labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(inputs)
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            nn.utils.clip_grad_norm_(self.parameters(), 3)
            self.optimizer.step()

    def __add__(self, other):
        return self.classifier.in_features + other.in_features

def check_tensor_size(size_limit):
    # Dummy check_tensor_size function to satisfy the requirement
    def inner_check(tensor):
        return tensor.numel() <= size_limit
    return inner_check

def create_model(in_shape, out_shape, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model_size = 500000
    net = Net(in_shape, out_shape, prm, device)
    temp_x = torch.rand(1, *in_shape)
    prev_size = None

    while True:
        net.train_setup(prm)
        check_size = check_tensor_size(model_size)

        def hook_fn(module, input, output):
            nonlocal prev_size
            if isinstance(output, torch.Tensor):
                new_size = output.data.nelement() * output.element_size()
                if check_size(new_size):
                    prev_size = new_size
                else:
                    raise ValueError("Exceeded model size limit.")

        net.layer4.register_forward_hook(hook_fn)

        try:
            net.learn(iter([(temp_x, torch.zeros(1))] * 2))
        except ValueError:
            break

        if prev_size is None:
            raise RuntimeError("Cannot build the model within the size limit.")

        # Replace layer4 with a smaller version
        layer4_channels = 256
        new_out_channels = prev_size // (6 * 6) ** 1.05
        if new_out_channels < layer4_channels:
            new_layer4 = nn.Sequential(
                Block(128, int(new_out_channels ** 0.9), stride=2, dropout=prm.get('dropout', 0.0)),
                nn.AdaptiveAvgPool2d((6, 6))
            )
            net.layer4 = new_layer4
        else:
            raise RuntimeError("Cannot build a larger layer.")

        # Check if we have reached the size limit
        total_params = sum(p.numel() for p in net.parameters() if p.requires_grad)
        if total_params <= model_size:
            break

        # If we exceed the limit, try to reduce the number of channels in the classifier
        num_classes = int(out_shape[0])
        new_classifier_size = prev_size // num_classes
        if new_classifier_size < prev_size:
            net.classifier = nn.Linear(prev_size, new_classifier_size)
        else:
            raise RuntimeError("Cannot reduce the classifier size.")

        # Recalculate the total size after potential changes
        total_params = sum(p.numel() for p in net.parameters() if p.requires_grad)
        if total_params <= model_size:
            break
        else:
            raise RuntimeError("Failed to fit within the size limit after adjustments.")

    return net