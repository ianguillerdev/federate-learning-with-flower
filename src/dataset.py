from flwr_datasets import FederatedDataset
from flwr_datasets.partitioner import IidPartitioner
from torch.utils.data import DataLoader
from src.utils import normalize

def load_data(partition_id): #id da partição

    partitioner = IidPartitioner(num_partitions=10)
    fds = FederatedDataset(
        dataset='ylecun/mnist',
        partitioners={'train': partitioner}
    )

    #faz o loading dos dados da partição
    partition = fds.load_partition(partition_id=partition_id)

    #separa em trainset e testset
    data = partition.train_test_split(test_size=0.2, seed=42)
    data = data.with_transform(normalize)
    trainset, testset = data['train'], data['test']

    trainloader = DataLoader(trainset, batch_size=32, shuffle=True)
    testloader = DataLoader(testset, batch_size=32, shuffle=True)

    return trainloader, testloader

