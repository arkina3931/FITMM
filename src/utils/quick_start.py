# coding: utf-8
# @email: enoche.chow@gmail.com

"""
Run application
##########################
"""
from logging import getLogger
from itertools import product
from utils.dataset import RecDataset
from utils.dataloader import TrainDataLoader, EvalDataLoader
from utils.logger import init_logger
from utils.configurator import Config
from utils.utils import init_seed, get_model, get_trainer, dict2str
import platform
import os


def _resolve_model_name(config):
    model_name = config['model']
    ablation_variant = config['ablation_variant']
    if model_name == 'FITMM' and ablation_variant not in (None, '', 'full'):
        return 'FITMM_ABLATION'
    return model_name


def quick_start(model, dataset, config_dict, save_model=True, mg=False):
    """Run training. The deprecated save_model argument is accepted for compatibility."""
    # merge config dict
    config = Config(model, dataset, config_dict, mg)
    init_logger(config)
    logger = getLogger()
    # print config infor
    logger.info('██Server: \t' + platform.node())
    logger.info('██Dir: \t' + os.getcwd() + '\n')
    logger.info(config)

    # load data
    dataset = RecDataset(config)
    # print dataset statistics
    logger.info(str(dataset))

    train_dataset, valid_dataset, test_dataset = dataset.split()
    logger.info('\n====Training====\n' + str(train_dataset))
    logger.info('\n====Validation====\n' + str(valid_dataset))
    logger.info('\n====Testing====\n' + str(test_dataset))

    # wrap into dataloader
    train_data = TrainDataLoader(config, train_dataset, batch_size=config['train_batch_size'], shuffle=True)
    (valid_data, test_data) = (
        EvalDataLoader(config, valid_dataset, additional_dataset=train_dataset, batch_size=config['eval_batch_size']),
        EvalDataLoader(config, test_dataset, additional_dataset=train_dataset, batch_size=config['eval_batch_size']))

    ############ Dataset loadded, run model
    best_params = None
    best_score = None
    best_checkpoint = None

    logger.info('\n\n=================================\n\n')

    # hyper-parameters
    hyper_ls = []
    if "seed" not in config['hyper_parameters']:
        config['hyper_parameters'] = ['seed'] + config['hyper_parameters']
    for i in config['hyper_parameters']:
        hyper_ls.append(config[i] or [None])
    # combinations
    combinators = list(product(*hyper_ls))
    total_loops = len(combinators)
    for idx, hyper_tuple in enumerate(combinators, 1):
        # random seed reset
        for j, k in zip(config['hyper_parameters'], hyper_tuple):
            config[j] = k
        init_seed(config['seed'])

        logger.info('========={}/{}: Parameters:{}={}======='.format(
            idx, total_loops, config['hyper_parameters'], hyper_tuple))

        # set random state of dataloader
        train_data.pretrain_setup()
        # model loading and initialization
        resolved_model_name = _resolve_model_name(config)
        if resolved_model_name != config['model']:
            logger.info(
                'Auto-switch model loader: %s + ablation_variant=%s -> %s',
                config['model'],
                config['ablation_variant'],
                resolved_model_name,
            )
        model = get_model(resolved_model_name)(config, train_data).to(config['device'])
        logger.info(model)

        # trainer loading and initialization
        trainer = get_trainer()(config, model, mg)
        score, valid_result, _ = trainer.fit(train_data, valid_data=valid_data)
        logger.info('Parameters: %s=%s, best valid: %s', config['hyper_parameters'], hyper_tuple,
                    dict2str(valid_result))
        if trainer.best_checkpoint is not None and (
            best_score is None or (score > best_score if config['valid_metric_bigger'] else score < best_score)
        ):
            best_params, best_score = hyper_tuple, score
            best_checkpoint = trainer.best_checkpoint
            best_valid_result = valid_result
        if idx < total_loops or hyper_tuple != best_params:
            del trainer, model

    if best_checkpoint is None:
        raise RuntimeError('No validation checkpoint available for final test')
    if hyper_tuple != best_params:
        for key, value in zip(config['hyper_parameters'], best_params):
            config[key] = value
        init_seed(config['seed'])
        train_data.pretrain_setup()
        model = get_model(_resolve_model_name(config))(config, train_data).to(config['device'])
        trainer = get_trainer()(config, model, mg)
    logger.info('Best validation configuration: %s=%s, valid: %s',
                config['hyper_parameters'], best_params, dict2str(best_valid_result))
    final_test = trainer.evaluate_best(test_data, best_checkpoint)
    return best_score, best_valid_result, final_test
