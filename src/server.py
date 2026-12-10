from flwr.app import (
    ArrayRecord,
    ConfigRecord,
    RecordDict,
    MessageType,
    Context
)
from flwr.serverapp import Grid, ServerApp
from flwr.serverapp.strategy import FedAvg
# from flwr.server import ServerConfig, ServerAppComponents
# from flwr.common import ndarrays_to_parameters
from src.utils import (
    SimpleModel,
    # get_weights,
    # device
)
from logging import log, INFO
import random

# Modificando método de seleção de clientes herdando a classe FedAvg
class FedAvgRandomSelect(FedAvg):

    #prepara o proximo round de treino -> seleção dos clientes
    def configure_train(self, server_round, arrays, config, grid):

        avaliable_clients = list(grid.get_node_ids())
        sample_clients = int(self.fraction_train * int(len(avaliable_clients))) #descobrindo numero de clientes disponíveis
        if sample_clients < self.min_train_nodes:
            log(INFO,
                'sample_clints=%s é menor que o mínimo de clientes padrão para o treino (%s)\nsample_clients atualizado para %s',
                 sample_clients, self.min_train_nodes, self.min_train_nodes
            )
            sample_clients = self.min_train_nodes

        log(INFO,
            'CLIENTES DISPONÍVEIS: %s\nSAMPLE: %s\nMIN_AVB_NODES: %s\nMIN_TRAIN_NODES: %s\n',
            len(avaliable_clients),
            sample_clients,
            self.min_available_nodes,
            self.min_train_nodes
        )
   
        node_ids = random.sample(
            population=avaliable_clients,
            k         =sample_clients
        ) #lista com os idxs do clientes selecionados

        #Colocando server_round como requerido pela documentação oficial
        config['server-round'] = server_round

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

#criando objeto do servidor 
app = ServerApp()

@app.main()
def main(
    grid: Grid,
    context: Context
) -> None:

    #definindo o modelo global novo
    global_model     = SimpleModel()
    torch_state_dict = global_model.state_dict()
    arrays           = ArrayRecord(torch_state_dict=torch_state_dict)

    #definição da strategy
    # strategy = FedAvgRandomSelect(
    #     min_train_nodes=3,
    #     fraction_train=1.0,
    #     min_available_nodes=3,
    # )

    strategy = FedAvgRandomSelect(
        fraction_train=0.5,
        min_train_nodes=3
    )

    train_config = ConfigRecord({
        'num_epochs' : 3

    })

    #inicialização do clico de treinamento federado
    result = strategy.start(
        grid=grid,
        initial_arrays=arrays,
        train_config=train_config
    )

    log(INFO, f'RESULTADOS DO TREINAMENTO FEDERADO:\n {result}\n')

# -> IMPLEMENTAÇÃO ANTIGA

# def fit_config(server_round):
#     config_dict = {
#         'local_epochs' : 2 if server_round < 3 else 5
#     }
#     return config_dict

# net = SimpleModel().to(device)
# params = ndarrays_to_parameters(get_weights(net)) #parametros iniciais

# def server_fn(context):

#     strategy = FedAvgRandomSelect(
#         min_train_nodes=3,        #fração de treino
#         fraction_train=1.0,    #fração de  
#         min_available_nodes=3
#     )
#     config = ServerConfig(
#         num_rounds=3
#     )

#     return ServerAppComponents(
#         strategy=strategy,
#         config=config
#     )

# server = ServerApp(
#     server_fn=server_fn
# )