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
            nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(out_channels)
        )
        self.shortcut = nn.Sequential()
        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )

    def forward(self, x):
        return nn.ReLU(inplace=True)(self.block(x) + self.shortcut(x))

class Net(nn.Module):
    def __init__(self, in_shape, out_shape, prm, device):
        super().__init__()
        self.device = device
        in_channels = in_shape[1] if len(in_shape) == 4 else in_shape[0]
        num_classes = out_shape[0]
        self.stem = nn.Sequential(
            nn.Conv2d(in_channels, 32, kernel_size=3, stride=1, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            Block(32, 32),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(32, 64, stride=1),
            nn.MaxPool2d(kernel_size=2, stride=2),
            Block(64, 128, stride=1),
            nn.MaxPool2d(kernel_size=2, stride=2)
        )
        self.classifier = nn.Linear(128, num_classes)
        self.momentum = prm.get('momentum', 0.9)

    def forward(self, x):
        x = self.stem(x)
        x = x.mean(dim=(2, 3))
        return self.classifier(x)

    def train_setup(self, prm):
        self.to(self.device)
        self.criteria = (nn.CrossEntropyLoss().to(self.device),)
        self.optimizer = torch.optim.SGD(
            self.parameters(),
            lr=prm.get('lr', 0.01),
            momentum=self.momentum,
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

class Hyperboloid:
    """
    This class is used to calculate the hyperboloid coordinates from a 3D point.
    It also provides methods to calculate the distance and the midpoint between two 3D points.
    """

    def __init__(self, point: list):
        """
        Initialize the hyperboloid object with a 3D point.

        Args:
            point (list): A 3D point [x, y, z]
        """

        self.x = point[0]
        self.y = point[1]
        self.z = point[2]

    def distance(self, point2: list):
        """
        Calculate the distance from the current point to another 3D point.

        Args:
            point2 (list): Another 3D point [x, y, z]

        Returns:
            float: The distance between the two points
        """

        x = self.x - point2[0]
        y = self.y - point2[1]
        z = self.z - point2[2]
        return (x ** 2 + y ** 2 + z ** 2) ** 0.5

    def midpoint(self, point2: list):
        """
        Calculate the midpoint between the current point and another 3D point.

        Args:
            point2 (list): Another 3D point [x, y, z]

        Returns:
            list: The midpoint between the two points [x, y, z]
        """

        x = (self.x + point2[0]) / 2
        y = (self.y + point2[1]) / 2
        z = (self.z + point2[2]) / 2
        return [x, y, z]

class HyperboloidPlotter:
    """
    This class is used to plot hyperboloid coordinates.
    """

    def __init__(self):
        """
        Initialize the hyperboloid plotter.
        """

        self.points = []

    def plot(self, point: list):
        """
        Add a point to the plot.

        Args:
            point (list): A 3D point [x, y, z]
        """

        self.points.append(Hyperboloid(point))

    def show(self):
        """
        Show the plot.
        """

        fig = plt.figure()
        ax = fig.add_subplot(111, projection='3d')

        for point in self.points:
            ax.scatter(point.x, point.y, point.z)

        plt.show()