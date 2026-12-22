import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        num_classes = out_shape[0]
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.pool1 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.conv2 = nn.Conv2d(32, 64, kernel_size=3, padding=1)
        self.bn2 = nn.BatchNorm2d(64)
        self.pool2 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.conv3 = nn.Conv2d(64, 128, kernel_size=3, padding=1)
        self.bn3 = nn.BatchNorm2d(128)
        self.pool3 = nn.MaxPool2d(kernel_size=2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.classifier = nn.Sequential(
            nn.Dropout(p=prm.get('dropout', 0.5)),
            nn.Linear(128 * 6 * 6, 512),
            nn.ReLU(inplace=True),
            nn.Linear(512, num_classes)
        )

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = nn.functional.relu(x)
        x = self.pool1(x)
        x = self.conv2(x)
        x = self.bn2(x)
        x = nn.functional.relu(x)
        x = self.pool2(x)
        x = self.conv3(x)
        x = self.bn3(x)
        x = nn.functional.relu(x)
        x = self.pool3(x)
        x = self.avgpool(x)
        x = x.flatten(1)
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
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()

# Generate a dummy in_shape to adhere to input shape contract
in_channels = 3  # Correspponds to RGB for CIFAR-10
in_height = in_width = 32  # Height and Width for CIFAR-10 images
dummy_in_shape = (1, in_channels, in_height, in_width)
out_shape = (10,)  # Number of classes for CIFAR-10
prm = {'lr': 0.01, 'momentum': 0.9}  # Example hyperparameter values
device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')

# Verify the model meets the parameter requirements and build the complete model
def check_train_setup(model):
    prm = {'lr': 0.01, 'momentum': 0.9}  # Example hyperparameter values
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    train_data = [torch.zeros(1, in_channels, in_height, in_width).to(device), torch.zeros(1, dtype=torch.long).to(device)]
    model.train_setup(prm)
    model.learn(train_data)

# The below function is called by the evaluator to produce an error if the model fails to build correctly.
def build_model(in_shape, out_shape, prm):
    try:
        model = Net(in_shape, out_shape, prm, device)
        model_size = sum(p.numel() for p in model.parameters() if p.requires_grad)
        assert model_size <= 500000, 'Model size is too large'
        check_train_setup(model)
    except Exception as e:
        raise ValueError(f'Model could not be built: {e}')
    return model