import torch
import torch.nn as nn

def supported_hyperparameters():
    return {'lr', 'momentum'}

class TinyBlock(nn.Module):
    expansion = 1
    
    def __init__(self, in_channels, hidden_channels, stride=1):
        super(TinyBlock, self).__init__()
        self.conv1 = nn.Conv2d(in_channels, hidden_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(hidden_channels)
        self.relu = nn.ReLU(inplace=True)
        
        self.conv2 = nn.Conv2d(hidden_channels, hidden_channels * self.expansion, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(hidden_channels * self.expansion)

        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != hidden_channels * self.expansion:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, hidden_channels * self.expansion, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(hidden_channels * self.expansion)
            )
            
    def forward(self, x):
        identity = x
        
        out = self.conv1(x)
        out = self.bn1(out)
        out = self.relu(out)

        out = self.conv2(out)
        out = self.bn2(out)

        out += self.shortcut(identity)
        out = self.relu(out)
        
        return out


class Net(nn.Module):
    def __init__(self, in_shape: tuple, out_shape: tuple, prm: dict, device: torch.device) -> None:
        super(Net, self).__init__()
        self.device = device

        in_channels = in_shape[1]
        num_classes = out_shape[0]
        base_width = 16
        depth = [2, 2, 2]
        self.depth = sum(depth)
        
        self.conv1 = nn.Conv2d(in_channels, base_width, kernel_size=7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(base_width)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        self.layers = nn.Sequential(*self._make_layer(base_width, 64, depth[0]),
                                   *self._make_layer(64, 128, depth[1], stride=2),
                                   *self._make_layer(128, 256, depth[2], stride=2))

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(256 * TinyBlock.expansion, num_classes)

        self.apply(_weights_init_kaiming_normal_)

    def _make_layer(self, in_channels: int, hidden_channels: int, blocks_num: int, stride=1) -> nn.Sequential:
        strides = [stride] + [1]*(blocks_num - 1)
        layers = []
        for stride in strides:
            layers.append(TinyBlock(in_channels,hidden_channels,stride))
            in_channels = hidden_channels* TinyBlock.expansion
        return nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)

        x = self.layers(x)

        x = self.avgpool(x)
        x = x.view(x.size(0),-1)
        x = self.fc(x)
        return x

    def train_setup(self, prm):
        self.to(self.device)
        self.criterion = nn.CrossEntropyLoss().to(self.device)
        self.optimizer = torch.optim.SGD(self.parameters(), lr=prm['lr'], momentum=prm['momentum'], 
                                          weight_decay=prm.get('weight_decay', 1e-4))


    def learn(self, data_loader):
        self.train()
        running_loss = 0.0
        for images, labels in data_loader:
            images, labels = images.to(self.device), labels.to(self.device)
            self.optimizer.zero_grad()
            outputs = self(images)
            loss = self.criterion(outputs, labels)
            loss.backward()
            self.optimizer.step()
            running_loss += loss.item()
        return running_loss / len(data_loader)


def _fill_up_weights(weight):
    kernel_size = 3
    # Making the filter weights based on the symmetrical kernel method.
    # For example, a 3x3 kernel would look like this [[1, 2, 1],[2, 4, 2],[1, 2, 1]]
    # In this case we multiply the kernel size by 2 and subtract one to get a center point.
    # We fill the matrix symmetrically around the center point. 
    middle = kernel_size // 2
    original = np.zeros([kernel_size, kernel_size])
    original[middle, middle] = 2.0
    count = 2
    for i in range(middle + 1, kernel_size):
        count = count + 2
        r = count - 1
        original[i][middle] = r
        original[middle][i] = r
    for i in range(middle - 1, -1, -1):
        count = count + 2
        r = count - 1
        original[i][middle] = r
        original[middle][i] = r
    original /= 13
    filter_size = kernel_size
    ind = (filter_size - 1) // 2

    # Using numpy to generate a gaussian kernel
    g = npTensor(original)
    g_x = nn.Parameter(g, requires_grad=False)
    g_y = nn.Parameter(g.T, requires_grad=False)

    # Generating filters for both the horizontal and vertical directions
    v_filter = torch.FloatTensor([[0, 0, 0],
                                 [-1, 1, 0],
                                 [0, 0, 0]])
    h_filter = torch.FloatTensor([[0, -1, 0],
                                 [0, 1, 0],
                                 [0, 0, 0]])

    x = nn.Parameter(v_filter.unsqueeze(0).unsqueeze(0), requires_grad=False)
    y = nn.Parameter(h_filter.unsqueeze(0).unsqueeze(0), requires_grad=False)

    x = nn.functional.pad(x, [1, 1, 0, 0], "constant", 0)
    y = nn.functional.pad(y, [1, 1, 0, 0], "constant", 0)

    w = torch.zeros_like(weight)
    w.requires_grad_(False)

    w[:, :, ind, ind] = g_x
    w[:, :, ind, ind + 1] = g_y
    w[:, :, ind, ind + 2] = 1.0

    w[:, :, ind + 1, ind] = x[:, :, 1, :]
    w[:, :, ind + 1, ind + 1] = y[:, :, :, 1]
    w[:, :, ind + 1, ind + 2] = 0.0

    w[:, :, ind + 2, ind] = 0.0
    w[:, :, ind + 2, ind + 1] = 0.0
    w[:, :, ind + 2, ind + 2] = 1.0

    factor = (kernel_size + 1) // 2
    pad = kernel_size // 2

    up = nn.functional.conv2d(w, w.transpose(2, 3), padding=[pad, 0], groups=num_groups)
    up = nn.functional.conv2d(up, w.transpose(2, 3), padding=[0, pad], groups=num_groups)

    for k in range(num_groups):
        w[:, k, :, :] = up[k * ch_out:(k + 1) * ch_out, k * ch_in:(k + 1) * ch_in, :, :]

    return w


def _weights_init_kaiming_normal_(m):
    classname = m.__class__.__name__
    if isinstance(m, nn.Linear):
        nn.init.kaiming_normal_(m.weight.data, a=0, mode='fan_in')
        m.bias.data.fill_(0.01)
    elif isinstance(m, nn.Conv2d):
        nn.init.kaiming_normal_(m.weight.data, a=0, mode='fan_in')
        if m.bias is not None:
            m.bias.data.fill_(0.01)
    elif isinstance(m, nn.BatchNorm2d):
        nn.init.constant_(m.weight.data, 1.)
        nn.init.constant_(m.bias.data, 0.)