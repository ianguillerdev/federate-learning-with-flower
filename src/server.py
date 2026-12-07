from flwr.app import (
    RecordDict,
    MessageType
)
from flwr.common import ndarrays_to_parameters
from flwr.server import ServerConfig, ServerApp, ServerAppComponents
from flwr.serverapp.strategy import FedAvg
import numpy as np
from utils import (
    SimpleModel,
    get_weights,
    device
)
from logging import log, INFO


def fit_config(server_round):
    config_dict = {
        'local_epochs' : 2 if server_round < 3 else 5
    }
    return config_dict

net = SimpleModel().to(device)
params = ndarrays_to_parameters(get_weights(net)) #parametros iniciais

# Modificando método de seleção de clientes herdando a classe FedAvg
class FedAvgRandomSelect(FedAvg):

    def __init__(self, fraction_train = 1, fraction_evaluate = 1, min_train_nodes = 2, min_evaluate_nodes = 2, min_available_nodes = 2, weighted_by_key = "num-examples", arrayrecord_key = "arrays", configrecord_key = "config", train_metrics_aggr_fn = None, evaluate_metrics_aggr_fn = None):
        super().__init__(fraction_train, fraction_evaluate, min_train_nodes, min_evaluate_nodes, min_available_nodes, weighted_by_key, arrayrecord_key, configrecord_key, train_metrics_aggr_fn, evaluate_metrics_aggr_fn)()


    #prepara o proximo round de treino -> seleção dos clientes
    def configure_train(self, server_round, arrays, config, grid):

        sample_clients = int(self.fraction_train * int(len(list(grid.get_node_ids())))) #descobrindo numero de clientes disponíveis
        if sample_clients < self.min_train_nodes:
            log(INFO,
                'sample_clints=%s é menor que o mínimo de clientes padrão para o treino (%s)\nsample_clients atualizado para %s',
                 sample_clients, self.min_train_nodes, self.min_train_nodes
            )
            sample_clients = self.min_train_nodes

        all_ids  = list(grid.get_node_ids())
        node_ids = np.random.choice(all_ids, sample_clients) #lista com os idxs do clientes selecionados

        #criando RecordDict -> um dicionário especializado do flower
        record = RecordDict({
            self.arrayrecord_key  : arrays,
            self.configrecord_key : config
        }) 
        
        return self._construct_messages(
            record=record,
            node_ids=node_ids,
            message_type=MessageType.TRAIN 
        )

#TODO: adicionar DP
def server_fn(context):

    strategy = FedAvgRandomSelect(
        min_train_nodes=3,        #fração de treino
        fraction_train=1.0,    #fração de  
        min_available_nodes=3
    )
    config = ServerConfig(
        num_rounds=3
    )

    return ServerAppComponents(
        strategy=strategy,
        config=config
    )

server = ServerApp(
    server_fn=server_fn
)