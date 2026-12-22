import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class Block(nn.Module):
    def __init__(self, in_channels, out_channels, stride=1):
        super().__init__()
        self.block = nn.Sequential(
            nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels)
        )
        self.downsample = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        residual = self.downsample(x)
        x = self.block(x)
        x += residual
        return nn.functional.relu(x)

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        self.features = nn.Sequential(
            Block(in_shape[1], 64),
            nn.MaxPool2d(2, 2),
            Block(64, 192, stride=2),
            Block(192, 192),
            nn.MaxPool2d(2, 2),
            Block(192, 384, stride=2),
            Block(384, 384),
            nn.MaxPool2d(2, 2),
            Block(384, 256, stride=2),
            Block(256, 256)
        )
        self.classifier = nn.Linear(256, out_shape[0])
        self.dropout = nn.Dropout(prm.get('dropout', 0.2))
        self._initialize_weights()

    def _initialize_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv2d):
                nn.init.normal_(m.weight, mean=0, std=0.1)
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
            elif isinstance(m, nn.Linear):
                nn.init.normal_(m.weight, mean=0, std=0.1)
                nn.init.zeros_(m.bias)

    def forward(self, x):
        x = self.features(x)
        x = x.mean(dim=(2, 3))
        x = self.dropout(x)
        x = self.classifier(x)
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
            self.optimizer.step()

class epsilon:
    def __init__(self, value):
        self.value = value

def approx_equal(x, y, rel_tol=1e-09, abs_tol=0.0):
    return abs(x-y) <= max(rel_tol * max(abs(x), abs(y)), abs_tol)

class _linalg_norm:
    @staticmethod
    def forward(ctx, tensor, norm_type=2, dim=None, keepdim=False, out=None, eps=1e-12):
        if norm_type == float('inf'):
            return tensor.abs().max(dim=dim, keepdim=keepdim)[0]
        elif norm_type == 0:
            return tensor.masked_fill(tensor==0, 0)
        elif norm_type == 1:
            return tensor.abs().sum(dim=dim, keepdim=keepdim)
        elif norm_type == 2:
            return torch._nn.l2norm(tensor, dim=dim, keepdim=keepdim, eps=eps)
        elif norm_type == -2:
            return torch._nn.l2norm(tensor, dim=dim, keepdim=keepdim, eps=eps)
        elif norm_type == -1:
            return tensor.abs().sum(dim=dim, keepdim=keepdim)
        else:
            return torch._nn.lpnorm(tensor, norm_type, dim, keepdim, out)

    @staticmethod
    def backward(ctx, grad_output):
        input = ctx.saved_tensors[0]
        norm_type = ctx.norm_type
        if norm_type == float('inf'):
            return _linalg_norm.max_backward(input, grad_output)
        elif norm_type == 0:
            return _linalg_norm.zero_backward(input, grad_output)
        elif norm_type == 1:
            return _linalg_norm.sum_backward(input, grad_output)
        elif norm_type == 2:
            return _linalg_norm.l2_backward(input, grad_output)
        elif norm_type == -2:
            return _linalg_norm.l2_backward(input, grad_output)
        elif norm_type == -1:
            return _linalg_norm.sum_backward(input, grad_output)
        else:
            return _linalg_norm.lp_backward(input, grad_output)

    @staticmethod
    def max_backward(tensor, grad_output):
        return torch.max(tensor, torch.zeros_like(tensor)).backward(grad_output)

    @staticmethod
    def zero_backward(tensor, grad_output):
        tensor.masked_fill_(tensor==0, 0).backward(grad_output)

    @staticmethod
    def sum_backward(tensor, grad_output):
        tensor.abs().sum().backward(grad_output)

    @staticmethod
    def l2_backward(tensor, grad_output):
        return torch._nn.l2norm_backward(tensor, grad_output)

    @staticmethod
    def lp_backward(tensor, grad_output):
        return torch._nn.lpnorm_backward(tensor, grad_output)

class norm:
    @staticmethod
    def forward(tensor, p=2, dim=None, keepdim=False, dtype=None, out=None, eps=1e-12):
        return _linalg_norm.forward(None, tensor, norm_type=p, dim=dim, keepdim=keepdim, dtype=dtype, out=out, eps=eps)

    @staticmethod
    def backward(tensor, grad_output):
        return _linalg_norm.backward(None, tensor, grad_output)

def random_seed(seed):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    return torch.manual_seed(seed)

class FeatureExtractor:
    def __init__(self, net):
        self.net = net
        self.train(False)

    def train(self, mode=True):
        self.net.train(mode)

    def forward(self, x):
        return self.net.extract(x)

class MultiBlock(nn.Module):
    def __init__(self, in_channels, out_channels, groups=1, depthwise=False):
        super().__init__()