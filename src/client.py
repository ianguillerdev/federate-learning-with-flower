# from logging import INFO
# from flwr.common.logger import log
# from flwr.client import Client, ClientApp, NumPyClient
from flwr.clientapp import ClientApp
from flwr.app import (
    Message,
    MetricRecord, 
    ArrayRecord,
    RecordDict,
    Context
)
from src.dataset import load_data
from src.utils import (
    SimpleModel,
    train_model,
    evaluate_model,
    # set_weights,
    # get_weights,
    # device
)

#se define o objeto app anteriormente ne API moderna
app = ClientApp()

@app.train()
def train(
    msg : Message,
    context : Context
):

    # importando os dados do respectivo cliente
    partition_id = int(context.node_config['partition-id'])
    trainloader, _ = load_data(partition_id)
    model = SimpleModel()

    arrays = msg.content['arrays']
    model.load_state_dict(
        arrays.to_torch_state_dict()
    )

    train_loss = train_model(
        model=model,
        trainloader=trainloader,
        num_epochs=msg.content['config']['num_epochs']
    )

    #salvar parametros e métricas do modelo
    arrays = ArrayRecord({
        'arrays' : model.state_dict()
    })

    metrics = MetricRecord({
        'train_loss'  : train_loss,
        'num-examples': len(trainloader)
    })

    content = RecordDict({
        'arrays' : arrays,
        'metrics': metrics
    })

    return Message(content=content, reply_to=msg)

@app.evaluate()
def evaluate(
    msg: Message,
    context: Context,
):

    partition_id = int(context.node_config['partition-id'])
    _, testloader = load_data(partition_id)
    model = SimpleModel()

    array = msg.content['arrays']
    model.load_state_dict(array.to_torch_state_dict())

    eval_loss, accurracy = evaluate_model(
        model=model,
        testloader=testloader
    )

    metrics = MetricRecord({
        'eval_loss': eval_loss,
        'accurracy': accurracy,
        'num-examples': len(testloader)
    })

    content = RecordDict({'metrics': metrics})

    return Message(content=content, reply_to=msg)


# -> Implementação Legada

# class FlowerClient(NumPyClient):
#     def __init__(self, net, trainloader, testloader):
#         super().__init__()
#         self.net = net
#         self.trainloader = trainloader
#         self.testloader = testloader

#     def fit(self, parameters, config):
#         set_weights(self.net, parameters)                     #recupera parametros em tensor

#         epochs = config['local_epochs']
#         log(INFO, f"Epocas treindas: {epochs}")
#         train_model(self.net, self.trainloader, num_epochs=epochs) 
#         return get_weights(self.net), len(self.trainloader), {} #retorna os modelos em numpy arrays


#     def evaluate(self, parameters, config): # -> esse método avalia o CLIENTE ( modelo local )
#         set_weights(self.net, parameters)
#         loss, accuracy = evaluate_model(self.net, self.testloader)
#         return loss, len(self.testloader), {'accuracy': accuracy}

# def client_fn(context) -> Client:
#     net = SimpleModel().to(device) #modelo inicial que terá parametros substituidos pelos do modelo global
#     partition_id = int(context.node_config['partition-id'])
#     client_trainloader, client_testloader = load_data(partition_id)
#     return FlowerClient(
#         net=net,
#         train_set=client_trainloader,
#         test_set=client_testloader
#     ).to_client()

# #criando uma instância para o cliente
# client = ClientApp(
#     client_fn=client_fn
# )