from torch import nn
import torch
import numpy as np
import pandas as pd
from torch_geometric.data import DataLoader

from FFiNet.train_evaluate.utils import EarlyStopping, evaluate_score, data2iter, multitask_mse, multitask_print, save_results, MESLoss_Weighted

def seed_all():
    np.random.seed(123)
    torch.manual_seed(123)
    torch.cuda.manual_seed_all(123)


def train(
        model: torch.nn.modules.container.Sequential,
        train_loader: DataLoader,
        eval_loader: DataLoader,
        test_loader: DataLoader, 
        train_args):
    print(f'training on {train_args.device}')
    seed_all()

    if train_args.writer:
        writer = {'epoch': [], 'train_loss': [], 'val_loss':[]}

    early_stopping = EarlyStopping(patience=train_args.patience, 
                                   path=train_args.model_save_path, 
                                   model_type=train_args.model_type, 
                                   tolerance=train_args.tolerance)
    model.to(train_args.device)
    if train_args.task == 'regression' and train_args.num_tasks == 1:
        criterion = nn.MSELoss()
    elif train_args.task == 'regression' and train_args.num_tasks > 1:
        criterion = multitask_mse()
    elif train_args.task == 'binary':
        criterion = nn.BCEWithLogitsLoss()
    else:
        criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=train_args.lr)

    for epoch in range(train_args.num_epochs):
        model.train()  # get in train mode
        loss_sum = 0
        num_examples = 0
        for i, batch in enumerate(train_loader):
            # forward
            batch = batch.to(train_args.device)
            y = batch.y.reshape((-1, train_args.num_tasks))

            outputs = model(batch)
            # weight = batch.weight.reshape((-1, train_args.num_tasks))

            # log scaling
            # y = torch.log10(y+1)
            
            loss = criterion(outputs, y)
            
            # backward
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            num_examples += y.shape[0]
            loss_sum += loss.item() * y.shape[0]

        val_metric = evaluate_score(model, eval_loader, train_args)
        
        # early stopping
        min_metrics = np.array(val_metric[train_args.metrics]).mean()
        if train_args.num_tasks > 1:
            min_metrics = val_metric['loss'].item()

        if train_args.task in ['binary', 'multi-class']:
            min_metrics = -val_metric[train_args.metrics]
        early_stopping(min_metrics, model)

        if early_stopping.early_stop:
            print('Early stopping!')
            break

        if epoch % train_args.interval == 0:
            if train_args.writer:
                writer['epoch'].append(epoch)
                writer['train_loss'].append(loss_sum / num_examples)
                writer['val_loss'].append(val_metric['loss'].item())
            if train_args.num_tasks == 1 and train_args.task == 'regression':
                print(f'epoch:{epoch}, loss ={loss_sum / num_examples: .4f}, '
                    f'val loss = {val_metric["loss"]:.4f}, '
                    f'val {train_args.metrics} = {np.round(val_metric[train_args.metrics][0], decimals=4)}, '
                    f'Earlystop counter = {early_stopping.counter}')
            elif train_args.num_tasks == 1 and train_args.task != 'regression':
                print(f'epoch:{epoch}, loss ={loss_sum / num_examples: .4f}, '
                f'val loss = {val_metric["loss"]:.4f}, '
                f'val {train_args.metrics} = {np.round(val_metric[train_args.metrics], decimals=4)}, '
                f'Earlystop counter = {early_stopping.counter}')
            else:
                multitask_print(val_metric[train_args.metrics], train_args.task_name if epoch==0 else None, epoch)

    if train_args.writer:
        train_args.count += 1
        pd.DataFrame(writer).to_csv((train_args.results_dir + train_args.model_type + '_loss_epoch' + str(train_args.count)) + '.csv')
    
    model.load_state_dict(torch.load(train_args.model_save_path + train_args.model_type + '.pt'))
    test_metric = evaluate_score(model, test_loader, train_args)
    val_metric = evaluate_score(model, eval_loader, train_args)
    if train_args.num_tasks == 1 and train_args.task == 'regression':
        print(f'test {train_args.metrics} = {np.round(test_metric[train_args.metrics][0], decimals=4)}, '
          f'val {train_args.metrics} = {np.round(val_metric[train_args.metrics][0], decimals=4)}')
    elif train_args.num_tasks == 1 and train_args.task != 'regression':
        print(f'test {train_args.metrics} = {np.round(test_metric[train_args.metrics], decimals=4)}, '
          f'val {train_args.metrics} = {np.round(val_metric[train_args.metrics], decimals=4)}')
    else:
        multitask_print(test_metric[train_args.metrics], train_args.task_name, 'test')
        multitask_print(val_metric[train_args.metrics], None, 'val')

    torch.cuda.empty_cache()
    if train_args.save == True:
        save_results(model, test_loader, train_args)
    return test_metric, val_metric


def evaluate(n, data_path, model_class, model_args, train_args):
    test_metric = []
    val_metric = []

    if train_args.logs:
            print('\n', end='')
            print(f"hidden_dim = {model_args['hidden_dim']}")
            print(f"hidden_layers = {model_args['hidden_layers']}")
            print(f"num_heads = {model_args['num_heads']}")
            print(f"activation = {model_args['activation']}")
            print(f"dropout = {model_args['dropout']}")
            print(f"prediction_hidden_dim = {model_args['prediction_hidden_dim']}")
            print(f"prediction_layers = {model_args['prediction_layers']}")
            print(f"prediction_dropout = {model_args['prediction_dropout']}")
            print(f"batch_size = {train_args.batch_size}")
            print(f"patience = {train_args.patience}")
            print(f"lr = {train_args.lr}")
            print('---------------------------------------------------')

    for i in range(n):
        print(f'{i+1}\'s training process')
        model = model_class(
            feature_per_layer=[72] + [model_args['hidden_dim']] * model_args['hidden_layers'], 
            num_heads=model_args['num_heads'], 
            pred_hidden_dim=model_args['prediction_hidden_dim'], 
            pred_dropout=model_args['prediction_dropout'], 
            pred_layers=model_args['prediction_layers'], 
            activation=model_args['activation'], 
            dropout=model_args['dropout'],
            num_tasks=train_args.num_tasks
        )
        train_loader, val_loader, test_loader = data2iter(data_path=data_path, seed=i, train_args=train_args)
        train_args.model_type = model_class.__name__ + '_' + data_path.split('\\')[-1].split('.')[0] + f'({str(i)})'
        test, val= train(model, train_loader, val_loader, test_loader, train_args)
        test_metric.append(test[train_args.metrics])
        val_metric.append(val[train_args.metrics])
    test_metric, val_metric = np.array(test_metric), np.array(val_metric)
    print("#################################")
    if train_args.num_tasks == 1:
        print(f'test {train_args.metrics} = {np.mean(test_metric): .4f} ± {np.std(test_metric):.4f}; '
            f'val {train_args.metrics} = {np.mean(val_metric): .4f} ± {np.std(val_metric):.4f}')
    else:
        multitask_print(np.mean(test_metric, axis=0), train_args.task_name, 'test mean')
        multitask_print(np.std(test_metric, axis=0), None, 'test std')
        multitask_print(np.mean(val_metric, axis=0), None, 'val mean')
        multitask_print(np.std(val_metric, axis=0), None, 'val std')
    return np.mean(test_metric), np.mean(val_metric)


def transfer(n, data_path, model_class, model_args, train_args, tranfer_model):
    test_metric = []
    val_metric = []

    if train_args.logs:
            print('\n', end='')
            print(f"hidden_dim = {model_args['hidden_dim']}")
            print(f"hidden_layers = {model_args['hidden_layers']}")
            print(f"num_heads = {model_args['num_heads']}")
            print(f"activation = {model_args['activation']}")
            print(f"dropout = {model_args['dropout']}")
            print(f"prediction_hidden_dim = {model_args['prediction_hidden_dim']}")
            print(f"prediction_layers = {model_args['prediction_layers']}")
            print(f"prediction_dropout = {model_args['prediction_dropout']}")
            print(f"batch_size = {train_args.batch_size}")
            print(f"patience = {train_args.patience}")
            print(f"lr = {train_args.lr}")
            print('---------------------------------------------------')

    for i in range(n):
        print(f'{i+1}\'s training process')
        model = model_class(
            feature_per_layer=[72] + [model_args['hidden_dim']] * model_args['hidden_layers'], 
            num_heads=model_args['num_heads'], 
            pred_hidden_dim=model_args['prediction_hidden_dim'], 
            pred_dropout=model_args['prediction_dropout'], 
            pred_layers=model_args['prediction_layers'], 
            activation=model_args['activation'], 
            dropout=model_args['dropout'],
            num_tasks=train_args.num_tasks
        )

        parameter_dict = torch.load(tranfer_model)
        model.load_state_dict(parameter_dict)

        for param in model.parameters():
            param.requires_grad = False

        for param in model.predict.parameters():
            param.requires_grad = True
            
        for param in model.ffi_model[1].transformer_encoder.parameters():
            param.requires_grad = True


        for name, param in model.named_parameters():
            print(name,param.requires_grad)

        train_loader, val_loader, test_loader = data2iter(data_path=data_path, seed=i, train_args=train_args)
        train_args.model_type = model_class.__name__ + '_' + data_path.split('\\')[-1].split('.')[0] + f'({str(i)})'
        test, val= train(model, train_loader, val_loader, test_loader, train_args)
        test_metric.append(test[train_args.metrics])
        val_metric.append(val[train_args.metrics])
    test_metric, val_metric = np.array(test_metric), np.array(val_metric)
    print("#################################")
    if train_args.num_tasks == 1:
        print(f'test {train_args.metrics} = {np.mean(test_metric): .4f} ± {np.std(test_metric):.4f}; '
            f'val {train_args.metrics} = {np.mean(val_metric): .4f} ± {np.std(val_metric):.4f}')
    else:
        multitask_print(np.mean(test_metric, axis=0), train_args.task_name, 'test mean')
        multitask_print(np.std(test_metric, axis=0), None, 'test std')
        multitask_print(np.mean(val_metric, axis=0), None, 'val mean')
        multitask_print(np.std(val_metric, axis=0), None, 'val std')
    return np.mean(test_metric), np.mean(val_metric)
