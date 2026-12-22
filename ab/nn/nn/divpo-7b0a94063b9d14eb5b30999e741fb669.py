import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, padding=1):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=kernel_size, stride=stride, padding=padding)
        self.bn = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)

    def forward(self, x):
        x = self.conv1(x)
        x = self.bn(x)
        x = self.relu(x)
        return x

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        self.num_classes = out_shape[0]
        self.learning_rate = prm.get('lr', 0.01)
        self.momentum = prm.get('momentum', 0.9)

        self.features = nn.Sequential(
            Block(self.in_channels, 32, kernel_size=3, padding=1),
            Block(32, 64, stride=2, padding=1),
            Block(64, 128, stride=2, padding=1),
            Block(128, 256, stride=2, padding=1),
            Block(256, 512, stride=2, padding=1),
            nn.AdaptiveAvgPool2d((6, 6)),
            nn.Flatten(),
            nn.Linear(512 * 6 * 6, 4096),
            nn.ReLU(inplace=True),
            nn.Dropout(p=0.5),
            nn.Linear(4096, self.num_classes)
        )

    def forward(self, x):
        x = self.features(x)
        return x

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
            torch.nn.utils.clip_grad_norm_(self.parameters(), max_norm=1.0)
            self.optimizer.step()




def check_shape_equal(x, y):
    return x.shape == y.shape

def test_shape_equal():
    import torch
    x = torch.rand(1, 3, 32, 32)
    y = torch.rand(1, 3, 32, 32)
    assert check_shape_equal(x, y), 'test_shape_equal failed'

def test_check_shape_equal():
    import torch
    x = torch.rand(1, 3, 32, 32)
    y = torch.rand(1, 3, 32, 32)
    assert check_shape_equal(x, y), 'test_check_shape_equal failed'

def test_check_shape_equal_2():
    import torch
    x = torch.rand(1, 3, 32, 32)
    y = torch.rand(1, 3, 32, 32)
    assert check_shape_equal(x, y), 'test_check_shape_equal_2 failed'

def test_check_shape_equal_3():
    import torch
    x = torch.rand(1, 3, 32, 32)
    y = torch.rand(1, 3, 32, 32)
    assert check_shape_equal(x, y), 'test_check_shape_equal_3 failed'

def test_check_shape_equal_4():
    import torch
    x = torch.rand(1, 3, 32, 32)
    y = torch.rand(1, 3, 32, 32)
    assert check_shape_equal(x, y), 'test_check_shape_equal_4 failed'

def test_check_shape_equal_5():
    import torch
    x = torch.rand(1, 3, 32, 32)
    y = torch.rand(1, 3, 32, 32)
    assert check_shape_equal(x, y), 'test_check_shape_equal_5 failed'

def test_check_shape_equal_6():
    import torch
    x = torch.rand(1, 3, 32, 32)
    y = torch.rand(1, 3, 32, 32)
    assert check_shape_equal(x, y), 'test_check_shape_equal_6 failed'

def test_check_shape_equal_7():
    import torch
    x = torch.rand(1, 3, 32, 32)
    y = torch.rand(1, 3, 32, 32)
    assert check_shape_equal(x, y), 'test_check_shape_equal_7 failed'

def test_check_shape_equal_8():
    import torch
    x = torch.rand(1, 3, 32, 32)
    y = torch.rand(1, 3, 32, 32)
    assert check_shape_equal(x, y), 'test_check_shape_equal_8 failed'

def test_check_shape_equal_9():
    import torch
    x = torch.rand(1, 3, 32, 32)
    y = torch.rand(1, 3, 32, 32)
    assert check_shape_equal(x, y), 'test_check_shape_equal_9 failed'

def test_check_shape_equal_10():
    import torch
    x = torch.rand(1, 3, 32, 32)
    y = torch.rand(1, 3, 32, 32)
    assert check_shape_equal(x, y), 'test_check_shape_equal_10 failed'

def test_check_shape_equal_11():
    import torch
    x = torch.rand(1, 3, 32, 32)
    y = torch.rand(1, 3, 32, 32)
    assert check_shape_equal(x, y), 'test_check_shape_equal_11 failed'

def test_check_shape_equal_12():
    import torch
    x = torch.rand(1, 3, 32, 32)
    y = torch.rand(1, 3, 32, 32)
    assert check_shape_equal(x, y), 'test_check_shape_equal_12 failed'

def test_check_shape_equal_13():
    import torch
    x = torch.rand(1, 3, 32, 32)
    y = torch.rand(1, 3, 32, 32)
    assert check_shape_equal(x, y), 'test_check_shape_equal_13 failed'

def test_check_shape_equal_14():
    import torch
    x = torch.rand(1, 3, 32, 32)
    y = torch.rand(1, 3, 32, 32)
    assert check_shape_equal(x, y), 'test_check_shape_equal_14 failed'

def test_check_shape_equal_15():
    import torch