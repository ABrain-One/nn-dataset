import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]  # adhere to the override instruction
        num_classes = out_shape[0]
        self.conv1 = nn.Conv2d(in_channels, 32, kernel_size=3, padding=1)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.avgpool = nn.AdaptiveAvgPool2d((6, 6))
        self.dropout = nn.Dropout(p=prm.get('dropout', 0.2))
        self.classifier = nn.Linear(32 * 6 * 6, num_classes)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.dropout(x)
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


def count_params(model):
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

def analyze_shapes(in_shape, prm):
    # Examine the shapes of intermediate layers to determine the smallest
    # kernel size for the first conv layer based on edge-friendly (small) parameters
    test_input = torch.zeros(in_shape, device='cpu')
    example_output = None
    kernel_size = 3  # start with a reasonable default
    for kernel_size in range(3, 8, 2):  # test odd sizes from 3 to 7
        try:
            tmp_model = Net(in_shape, out_shape=(1,), prm=prm, device='cpu')
            tmp_model.conv1 = nn.Conv2d(
                in_channels=in_shape[1],
                out_channels=32,
                kernel_size=(kernel_size, kernel_size),
                padding=1
            )
            tmp_model.to('cpu')
            with torch.no_grad():
                example_output = tmp_model(test_input)
            break  # success!
        except RuntimeError:
            continue  # size too large, try the next one

    # Adjust the input size for the next test based on the output shape
    next_in_shape = (1, example_output.shape[1], 8, 8) if len(in_shape) == 4 else (8 * 8 * example_output.shape[1],)
    return next_in_shape, kernel_size

def train_setup(net, prm):
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    net.train_setup(prm)
    return net, device

def get_model(in_shape, out_shape, prm):
    in_shape, kernel_size = analyze_shapes(in_shape, prm)
    prm['kernel_size'] = kernel_size  # save the smallest working kernel size
    model = Net(in_shape, out_shape, prm, device=torch.device('cpu'))
    total_params = count_params(model)
    print(f"Total Parameters: {total_params}")
    assert total_params <= 500000, "Model exceeds the parameter limit."
    return model