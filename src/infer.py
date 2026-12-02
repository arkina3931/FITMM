# coding: utf-8
"""Test-only inference entrypoint.

Load a saved checkpoint, rebuild the dataset/model with the repo-native path,
and run one test evaluation pass.
"""

import argparse
import os
import platform
import sys
from logging import getLogger

import torch

os.environ['NUMEXPR_MAX_THREADS'] = '48'


RUNTIME_CONFIG_KEYS = {
    'device',
    'gpu_id_list',
    'pop_items',
    'warm_users',
    'valid_metric_bigger',
}


def _ensure_src_cwd():
    src_dir = os.path.dirname(os.path.abspath(__file__))
    os.chdir(src_dir)
    if src_dir not in sys.path:
        sys.path.insert(0, src_dir)


def _torch_load(path, map_location='cpu'):
    try:
        return torch.load(path, map_location=map_location, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=map_location)


def _extract_state_dict(checkpoint):
    if isinstance(checkpoint, dict):
        if 'state_dict' in checkpoint:
            return checkpoint['state_dict']
        if 'model_state_dict' in checkpoint:
            return checkpoint['model_state_dict']
    return checkpoint


def _clean_state_dict(state_dict):
    if not isinstance(state_dict, dict):
        raise TypeError('Checkpoint state_dict must be a dict, got {}'.format(type(state_dict).__name__))
    cleaned = {}
    for key, value in state_dict.items():
        if isinstance(key, str) and key.startswith('module.'):
            cleaned[key[len('module.'):]] = value
        else:
            cleaned[key] = value
    return cleaned


def _checkpoint_config(checkpoint):
    if isinstance(checkpoint, dict) and isinstance(checkpoint.get('config'), dict):
        return dict(checkpoint['config'])
    return {}


def _build_config_dict(args, checkpoint):
    config_dict = _checkpoint_config(checkpoint)
    for key in RUNTIME_CONFIG_KEYS:
        config_dict.pop(key, None)

    config_dict['gpu_id'] = args.gpu_id
    config_dict['ablation_variant'] = args.ablation_variant
    config_dict['model'] = args.model
    config_dict['dataset'] = args.dataset
    return config_dict


def _validate_checkpoint_metadata(args, checkpoint):
    if not isinstance(checkpoint, dict) or args.allow_mismatch:
        return

    ckpt_model = checkpoint.get('model')
    ckpt_dataset = checkpoint.get('dataset')
    errors = []
    if ckpt_model is not None and str(ckpt_model) != str(args.model):
        errors.append('checkpoint model={} but CLI model={}'.format(ckpt_model, args.model))
    if ckpt_dataset is not None and str(ckpt_dataset) != str(args.dataset):
        errors.append('checkpoint dataset={} but CLI dataset={}'.format(ckpt_dataset, args.dataset))
    if errors:
        raise ValueError(
            'Checkpoint metadata mismatch: {}. Use --allow_mismatch to override.'.format('; '.join(errors))
        )


def _log_checkpoint_info(logger, checkpoint_path, checkpoint):
    logger.info('Checkpoint: {}'.format(os.path.abspath(checkpoint_path)))
    if not isinstance(checkpoint, dict):
        logger.info('Checkpoint format: naked state_dict')
        return

    if 'epoch' in checkpoint:
        logger.info('Checkpoint epoch: {}'.format(checkpoint['epoch']))
    if 'valid_metric' in checkpoint:
        logger.info('Checkpoint valid_metric: {}'.format(checkpoint['valid_metric']))
    if 'valid_score' in checkpoint:
        logger.info('Checkpoint valid_score: {}'.format(checkpoint['valid_score']))


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument('--model', '-m', type=str, required=True, help='name of model, e.g. PRISM_STAGE6')
    parser.add_argument('--dataset', '-d', type=str, required=True, help='name of dataset, e.g. baby')
    parser.add_argument(
        '--checkpoint',
        '--ckpt',
        '-c',
        type=str,
        required=True,
        help='path to a saved .pt checkpoint',
    )
    parser.add_argument(
        '--gpu_id',
        '--gpuid',
        type=str,
        default='0',
        help='physical GPU id to use when use_gpu=True',
    )
    parser.add_argument(
        '--ablation_variant',
        type=str,
        default='full',
        help='FITMM ablation variant, kept compatible with main.py',
    )
    parser.add_argument(
        '--non_strict',
        action='store_true',
        help='load checkpoint state_dict with strict=False',
    )
    parser.add_argument(
        '--allow_mismatch',
        action='store_true',
        help='allow checkpoint model/dataset metadata to differ from CLI arguments',
    )
    return parser.parse_args()


def main():
    _ensure_src_cwd()
    args = parse_args()
    checkpoint_path = os.path.abspath(args.checkpoint)
    checkpoint = _torch_load(checkpoint_path, map_location='cpu')
    _validate_checkpoint_metadata(args, checkpoint)

    from utils.configurator import Config
    from utils.logger import init_logger
    from utils.quick_start import _load_split_data
    from utils.utils import dict2str, get_model, get_trainer, init_seed

    config_dict = _build_config_dict(args, checkpoint)
    config = Config(args.model, args.dataset, config_dict)
    init_logger(config)
    logger = getLogger()
    logger.info('閳诲牃鏋匰erver: \t' + platform.node())
    logger.info('閳诲牃鏋匘ir: \t' + os.getcwd() + '\n')
    logger.info(config)
    _log_checkpoint_info(logger, checkpoint_path, checkpoint)

    init_seed(config['seed'])
    train_data, _, test_data = _load_split_data(config, logger)
    train_data.pretrain_setup()

    model = get_model(config['model'])(config, train_data).to(config['device'])
    state_dict = _clean_state_dict(_extract_state_dict(checkpoint))
    load_result = model.load_state_dict(state_dict, strict=not args.non_strict)
    if args.non_strict:
        logger.info('Loaded checkpoint with strict=False: {}'.format(load_result))
    else:
        logger.info('Loaded checkpoint with strict=True')

    trainer = get_trainer()(config, model)
    test_result = trainer.evaluate(test_data, is_test=True, idx=0)
    logger.info('test result: \n' + dict2str(test_result))
    print('test result: \n' + dict2str(test_result))


if __name__ == '__main__':
    main()

