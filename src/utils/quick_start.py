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
import multiprocessing as mp
import os
import platform
import traceback


def _search_values(value):
    if value is None:
        return [None]
    if isinstance(value, (list, tuple)):
        return list(value) if len(value) > 0 else [None]
    return [value]


def _as_bool(value):
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        return value.strip().lower() in {'1', 'true', 'yes', 'y', 'on'}
    return bool(value)


def _best_checkpoint_path(config):
    checkpoint_dir = config['checkpoint_dir'] if 'checkpoint_dir' in config else 'saved'
    if checkpoint_dir is None:
        checkpoint_dir = 'saved'
    return os.path.join(
        checkpoint_dir,
        '{}-{}-best.pt'.format(config['model'], config['dataset']),
    )


def _reset_best_checkpoint(config, save_model, logger):
    if not save_model:
        return
    if 'save_trained_model' in config and not _as_bool(config['save_trained_model']):
        return

    checkpoint_path = _best_checkpoint_path(config)
    if os.path.isfile(checkpoint_path):
        os.remove(checkpoint_path)
        logger.info('Removed stale best checkpoint before this run: {}'.format(checkpoint_path))


def _build_hyper_combinations(config):
    if "seed" not in config['hyper_parameters']:
        config['hyper_parameters'] = ['seed'] + config['hyper_parameters']
    hyper_ls = []
    for i in config['hyper_parameters']:
        hyper_ls.append(_search_values(config[i]))
    return list(product(*hyper_ls))


def _load_split_data(config, logger):
    dataset = RecDataset(config)
    logger.info(str(dataset))

    train_dataset, valid_dataset, test_dataset = dataset.split()
    logger.info('\n====Training====\n' + str(train_dataset))
    logger.info('\n====Validation====\n' + str(valid_dataset))
    logger.info('\n====Testing====\n' + str(test_dataset))

    iid_field = config['ITEM_ID_FIELD']
    uid_field = config['USER_ID_FIELD']
    train_df = train_dataset.df

    item_counts = train_df[iid_field].value_counts()
    ranked_items = item_counts.index.tolist()
    num_items = len(ranked_items)
    num_pop = int(num_items * 0.2)
    pop_items = set(ranked_items[:num_pop])
    config['pop_items'] = pop_items
    logger.info(
        'Train interaction items: total=%s, popular=%s, niche=%s',
        num_items,
        len(pop_items),
        num_items - len(pop_items),
    )

    cold_start_threshold = 5
    user_counts = train_df[uid_field].value_counts()
    warm_users = user_counts[user_counts > cold_start_threshold].index.tolist()
    config['warm_users'] = set(warm_users)
    logger.info('User grouping based on training history (threshold=%s):', cold_start_threshold)
    logger.info('  Warm users (>5 interactions): %s', len(warm_users))
    logger.info('  Cold users (<=5 interactions): %s (in training set)', len(user_counts) - len(warm_users))

    train_data = TrainDataLoader(config, train_dataset, batch_size=config['train_batch_size'], shuffle=True)
    valid_data = EvalDataLoader(
        config,
        valid_dataset,
        additional_dataset=train_dataset,
        batch_size=config['eval_batch_size'],
    )
    test_data = EvalDataLoader(
        config,
        test_dataset,
        additional_dataset=train_dataset,
        batch_size=config['eval_batch_size'],
    )
    return train_data, valid_data, test_data


def _train_one_hyper(
    config,
    train_data,
    valid_data,
    test_data,
    hyper_tuple,
    loop_idx,
    total_loops,
    save_model,
    mg,
    logger,
):
    for j, k in zip(config['hyper_parameters'], hyper_tuple):
        config[j] = k
    init_seed(config['seed'])

    logger.info('========={}/{}: Parameters:{}={}======='.format(
        loop_idx + 1, total_loops, config['hyper_parameters'], hyper_tuple))

    train_data.pretrain_setup()
    model = get_model(config['model'])(config, train_data).to(config['device'])
    logger.info(model)

    trainer = get_trainer()(config, model, mg)
    best_valid_score, best_valid_result, _ = trainer.fit(
        train_data,
        valid_data=valid_data,
        saved=save_model,
    )
    logger.info('best valid result: {}'.format(dict2str(best_valid_result)))
    return hyper_tuple, best_valid_result, trainer


def _finalize_with_best_valid(config, hyper_ret, test_data, trainers, logger):
    """Restore the best-on-validation weights and evaluate the test split once.

    Test data is touched exactly once, after every configuration has finished,
    so no model selection ever sees test scores.
    """
    best_idx = _best_result_index(config, hyper_ret)
    best_trainer = trainers[best_idx]
    if best_trainer.best_checkpoint is None:
        raise RuntimeError('No validation checkpoint available for final test')
    logger.info('Best validation configuration: %s=%s, valid: %s',
                config['hyper_parameters'],
                hyper_ret[best_idx][0],
                dict2str(hyper_ret[best_idx][1]))
    final_test = best_trainer.evaluate_best(test_data, best_trainer.best_checkpoint)
    hyper_ret[best_idx] = (hyper_ret[best_idx][0], hyper_ret[best_idx][1], final_test)
    return best_trainer.best_valid_score, hyper_ret[best_idx][1], final_test


def _best_result_index(config, hyper_ret):
    val_metric = config['valid_metric'].lower()
    scores = [result[1][val_metric] for result in hyper_ret]
    if config['valid_metric_bigger']:
        return max(range(len(hyper_ret)), key=lambda idx: scores[idx])
    return min(range(len(hyper_ret)), key=lambda idx: scores[idx])


def _log_search_summary(logger, config, hyper_ret):
    best_test_idx = _best_result_index(config, hyper_ret)

    logger.info('\n============All Over=====================')
    for (p, k, v) in hyper_ret:
        logger.info('Parameters: {}={},\n best valid: {}'.format(
            config['hyper_parameters'],
            p,
            dict2str(k),
        ))

    logger.info('\n\n█████████████ BEST ████████████████')
    logger.info('\tParameters: {}={},\nValid: {}'.format(
        config['hyper_parameters'],
        hyper_ret[best_test_idx][0],
        dict2str(hyper_ret[best_test_idx][1]),
    ))


def _multi_gpu_worker(model, dataset, base_config_dict, save_model, mg, gpu_id, jobs, total_loops, result_queue):
    try:
        worker_config_dict = dict(base_config_dict or {})
        worker_config_dict['gpu_id'] = gpu_id
        worker_config_dict['log_suffix'] = 'gpu{}'.format(gpu_id)
        config = Config(model, dataset, worker_config_dict, mg)
        init_logger(config)
        logger = getLogger()
        logger.info('[Multi-GPU Search] worker on gpu_id=%s, jobs=%s', gpu_id, [idx + 1 for idx, _ in jobs])
        logger.info('鈻堚枅Server: \t' + platform.node())
        logger.info('鈻堚枅Dir: \t' + os.getcwd() + '\n')
        logger.info(config)

        train_data, valid_data, test_data = _load_split_data(config, logger)
        for loop_idx, hyper_tuple in jobs:
            result = _train_one_hyper(
                config,
                train_data,
                valid_data,
                test_data,
                hyper_tuple,
                loop_idx,
                total_loops,
                save_model,
                mg,
                logger,
            )
            # The trainer lives in this process, so the test split is scored here.
            # Cross-process results carry metrics only, never a live model.
            trainer = result[2]
            final_test = None
            if trainer.best_checkpoint is not None:
                final_test = trainer.evaluate_best(test_data, trainer.best_checkpoint)
            result_queue.put({
                'type': 'result',
                'gpu_id': gpu_id,
                'loop_idx': loop_idx,
                'result': (result[0], result[1], final_test),
            })
        result_queue.put({'type': 'done', 'gpu_id': gpu_id})
    except Exception:
        result_queue.put({
            'type': 'error',
            'gpu_id': gpu_id,
            'traceback': traceback.format_exc(),
        })


def _run_multi_gpu_search(model, dataset, config_dict, save_model, mg, config, combinators, logger):
    gpu_ids = list(config['gpu_id_list'] or [])
    jobs_by_gpu = []
    for rank, gpu_id in enumerate(gpu_ids):
        jobs = [(idx, hyper_tuple) for idx, hyper_tuple in enumerate(combinators) if idx % len(gpu_ids) == rank]
        if jobs:
            jobs_by_gpu.append((gpu_id, jobs))

    logger.info(
        '[Multi-GPU Search] enabled: gpu_ids=%s, total_loops=%s, workers=%s',
        gpu_ids,
        len(combinators),
        len(jobs_by_gpu),
    )

    ctx = mp.get_context('spawn')
    result_queue = ctx.Queue()
    processes = []
    base_config_dict = dict(config_dict or {})
    for gpu_id, jobs in jobs_by_gpu:
        process = ctx.Process(
            target=_multi_gpu_worker,
            args=(model, dataset, base_config_dict, save_model, mg, gpu_id, jobs, len(combinators), result_queue),
        )
        process.start()
        processes.append(process)

    results = []
    finished_workers = 0
    try:
        while finished_workers < len(processes):
            message = result_queue.get()
            if message['type'] == 'result':
                results.append((message['loop_idx'], message['result']))
                logger.info(
                    '[Multi-GPU Search] finished {}/{} on gpu_id={}: Parameters:{}={}'.format(
                        message['loop_idx'] + 1,
                        len(combinators),
                        message['gpu_id'],
                        config['hyper_parameters'],
                        message['result'][0],
                    )
                )
            elif message['type'] == 'done':
                finished_workers += 1
                logger.info('[Multi-GPU Search] worker done on gpu_id=%s', message['gpu_id'])
            elif message['type'] == 'error':
                for process in processes:
                    if process.is_alive():
                        process.terminate()
                raise RuntimeError(
                    '[Multi-GPU Search] worker failed on gpu_id={}\n{}'.format(
                        message['gpu_id'],
                        message['traceback'],
                    )
                )
    finally:
        for process in processes:
            process.join()

    results.sort(key=lambda x: x[0])
    hyper_ret = [result for _, result in results]
    _log_search_summary(logger, config, hyper_ret)
    best_idx = _best_result_index(config, hyper_ret)
    return (hyper_ret[best_idx][1][config['valid_metric'].lower()],
            hyper_ret[best_idx][1],
            hyper_ret[best_idx][2])


def quick_start(model, dataset, config_dict, save_model=True, mg=False):
    """Run training. The deprecated save_model argument is accepted for compatibility."""
    # merge config dict
    config = Config(model, dataset, config_dict, mg)
    init_logger(config)
    logger = getLogger()
    # print config infor
    logger.info('鈻堚枅Server: \t' + platform.node())
    logger.info('鈻堚枅Dir: \t' + os.getcwd() + '\n')
    logger.info(config)

    _reset_best_checkpoint(config, save_model, logger)

    combinators = _build_hyper_combinations(config)
    if config['device'].type == 'cuda' and len(config['gpu_id_list'] or []) > 1 and len(combinators) > 1:
        _run_multi_gpu_search(model, dataset, config_dict, save_model, mg, config, combinators, logger)
        return

    # load data
    train_data, valid_data, test_data = _load_split_data(config, logger)

    ############ Dataset loadded, run model
    hyper_ret = []
    trainers = []
    total_loops = len(combinators)

    logger.info('\n\n=================================\n\n')
    for idx, hyper_tuple in enumerate(combinators):
        result = _train_one_hyper(
            config,
            train_data,
            valid_data,
            test_data,
            hyper_tuple,
            idx,
            total_loops,
            save_model,
            mg,
            logger,
        )
        # Keep metrics in hyper_ret for logging; the live trainer rides alongside
        # until the best-on-validation configuration is known.
        hyper_ret.append((result[0], result[1], {}))
        trainers.append(result[2])

        best_test_idx = _best_result_index(config, hyper_ret)
        logger.info('Current BEST:\nParameters: {}={},\nValid: {}\n\n\n'.format(
            config['hyper_parameters'],
            hyper_ret[best_test_idx][0],
            dict2str(hyper_ret[best_test_idx][1])))

    # log info
    _log_search_summary(logger, config, hyper_ret)

    return _finalize_with_best_valid(config, hyper_ret, test_data, trainers, logger)
