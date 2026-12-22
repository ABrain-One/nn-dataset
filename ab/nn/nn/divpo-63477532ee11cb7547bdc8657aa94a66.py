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
        self.conv1 = nn.Conv2d(self.in_channels, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.layer1 = self.make_layer(32, 32, 2, 1)
        self.layer2 = self.make_layer(32, 64, 2, 2)
        self.layer3 = self.make_layer(64, 128, 2, 2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Linear(128 * 6 * 6, self.num_classes)

        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, (nn.BatchNorm2d, nn.GroupNorm)):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)

    def make_layer(self, in_channels, out_channels, blocks, stride):
        layers = [nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1)]
        layers += [nn.BatchNorm2d(out_channels), nn.ReLU(inplace=True)]
        return nn.Sequential(*layers)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.pool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        return self.classifier(x)

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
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
            loss = self.criteria[0](outputs, labels)
            loss.backward()
            self.optimizer.step()

def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def train_setup(model, prm):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.train_setup(prm)
    model.device = device
    return model

def get_input_shape(dataset):
    # Adhere to the override for channels-first input shape (C, H, W)
    return (3, 32, 32)

def design_model(in_shape, out_shape, prm):
    in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # adheres to the override
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = Net(in_shape, out_shape, prm, device)
    prm['lr'] = 0.01  # default LR
    prm['momentum'] = 0.9  # default momentum
    total_params = count_params(model)

    # Generate a random architecture with parameters within the bound
    while total_params > 500000:
        layers = []
        in_channels = in_channels if in_channels <= 32 else 32  # cap at 32
        channels = [in_channels]
        for _ in range(4):  # 4-stage design
            out_channels = round(in_channels * 1.5)
            if out_channels > 1024:
                out_channels = 1024
            layers.append(('conv', in_channels, out_channels, 3, 1))
            in_channels = out_channels
            channels.append(in_channels)

        # Last layer should match the expected output channels for classification
        channels[-1] = 32  # ensure last layer has 32 channels for avgpool
        avg_pool_size = 7  # calculate the max possible avgpool size
        while True:
            possible_height = (in_shape[2] - avg_pool_size) % 2 == 0
            possible_width = (in_shape[3] - avg_pool_size) % 2 == 0
            if possible_height and possible_width:
                break
            avg_pool_size -= 1

        # Create the final classifier with the calculated avgpool size
        in_channels = channels[-1]
        in_size = avg_pool_size * avg_pool_size * in_channels
        classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d((avg_pool_size, avg_pool_size)),
            nn.Flatten(),
            nn.Linear(in_size, out_shape[0])
        )

        # Replace the existing classifier with the new one
        total_params = sum(p.numel() for p in model.parameters())

        model.layer4 = nn.Sequential(*layers)
        model.avgpool = nn.AdaptiveAvgPool2d((avg_pool_size, avg_pool_size))
        model.classifier = classifier

    return train_setup(model, prm)