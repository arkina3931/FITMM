# coding: utf-8
# @email: enoche.chow@gmail.com
"""
################################
"""
import os
import numpy as np
import pandas as pd
import torch
from collections import Counter
from utils.metrics import metrics_dict
from utils.popularity_slice import PopularitySliceEvaluator
from torch.nn.utils.rnn import pad_sequence
from utils.utils import get_local_time


# These metrics are typical in topk recommendations
topk_metrics = {metric.lower(): metric for metric in ['Recall', 'Recall2', 'Precision', 'NDCG', 'MAP']}


def cal_gini(d_counter):
    cum_degree = np.cumsum(sorted(np.append(d_counter, 0)))
    sum_degree = cum_degree[-1]
    if sum_degree == 0:
        return 0.0
    xarray = np.arange(len(cum_degree)) / (len(cum_degree) - 1)
    yarray = cum_degree / sum_degree
    if hasattr(np, "trapezoid"):
        b_area = np.trapezoid(yarray, x=xarray)
    else:
        b_area = np.trapz(yarray, x=xarray)
    a_area = 0.5 - b_area
    return a_area / (a_area + b_area)


class TopKEvaluator(object):
    r"""TopK Evaluator is mainly used in ranking tasks. Now, we support six topk metrics which
    contain `'Hit', 'Recall', 'MRR', 'Precision', 'NDCG', 'MAP'`.

    Note:
        The metrics used calculate group-based metrics which considers the metrics scores averaged
        across users. Some of them are also limited to k.

    """

    def __init__(self, config):
        self.config = config
        self.metrics = config['metrics']
        self.topk = config['topk']
        self.save_recom_result = config['save_recommended_topk']
        self.pop_items = config['pop_items'] if 'pop_items' in config else None
        self.warm_users = config['warm_users'] if 'warm_users' in config else None
        self.pop_mask = None
        self.pop_slice_evaluator = None
        self.pop_slice_train_dataset_id = None
        self._check_args()

    def collect(self, interaction, scores_tensor, full=False):
        """collect the topk intermediate result of one batch, this function mainly
        implements padding and TopK finding. It is called at the end of each batch

        Args:
            interaction (Interaction): :class:`AbstractEvaluator` of the batch
            scores_tensor (tensor): the tensor of model output with size of `(N, )`
            full (bool, optional): whether it is full sort. Default: False.

        """
        user_len_list = interaction.user_len_list
        if full is True:
            scores_matrix = scores_tensor.view(len(user_len_list), -1)
        else:
            scores_list = torch.split(scores_tensor, user_len_list, dim=0)
            scores_matrix = pad_sequence(scores_list, batch_first=True, padding_value=-np.inf)  # nusers x items

        # get topk
        _, topk_index = torch.topk(scores_matrix, max(self.topk), dim=-1)  # nusers x k

        return topk_index

    def evaluate(self, batch_matrix_list, eval_data, is_test=False, idx=0):
        """calculate the metrics of all batches. It is called at the end of each epoch

        Args:
            batch_matrix_list (list): the results of all batches
            eval_data (Dataset): the class of test data
            is_test: in testing?

        Returns:
            dict: such as ``{'Hit@20': 0.3824, 'Recall@20': 0.0527, 'Hit@10': 0.3153, 'Recall@10': 0.0329}``

        """
        pos_items = eval_data.get_eval_items()
        pos_len_list = eval_data.get_eval_len_list()
        topk_index = torch.cat(batch_matrix_list, dim=0).cpu().numpy()
        # if save recommendation result?
        if self.save_recom_result and is_test:
            dataset_name = self.config['dataset']
            model_name = self.config['model']
            max_k = max(self.topk)
            dir_name = os.path.abspath(self.config['recommend_topk'])
            if not os.path.exists(dir_name):
                os.makedirs(dir_name)
            file_path = os.path.join(dir_name, '{}-{}-idx{}-top{}-{}.csv'.format(
                model_name, dataset_name, idx, max_k, get_local_time()))
            x_df = pd.DataFrame(topk_index)
            x_df.insert(0, 'id', eval_data.get_eval_users())
            x_df.columns = ['id']+['top_'+str(i) for i in range(max_k)]
            x_df = x_df.astype(int)
            x_df.to_csv(file_path, sep='\t', index=False)
        assert len(pos_len_list) == len(topk_index)
        # if recom right?
        bool_rec_matrix = np.asarray([
            (np.asarray(list(positives) if isinstance(positives, (set, frozenset))
                        else positives).reshape(-1, 1) == recommended).any(axis=0)
            for positives, recommended in zip(pos_items, topk_index)
        ])

        # get metrics
        metric_dict = {}
        result_list = self._calculate_metrics(pos_len_list, bool_rec_matrix)
        for metric, value in zip(self.metrics, result_list):
            for k in self.topk:
                key = '{}@{}'.format(metric, k)
                metric_dict[key] = round(value[k - 1], 4)
        if is_test:
            self._add_popularity_metrics(metric_dict, pos_items, topk_index)
            self._add_user_group_metrics(metric_dict, pos_len_list, bool_rec_matrix, eval_data)
            self._add_diversity_metrics(metric_dict, topk_index, eval_data)
            self._add_popularity_slice_metrics(metric_dict, pos_items, topk_index, eval_data)
        return metric_dict

    def _add_popularity_metrics(self, metric_dict, pos_items, topk_index):
        if self.pop_items is None:
            return

        pop_pos_len_list = []
        pop_bool_rec_matrix = []
        niche_pos_len_list = []
        niche_bool_rec_matrix = []

        for gt_items, recommended_items in zip(pos_items, topk_index):
            gt_pop = [item for item in gt_items if item in self.pop_items]
            gt_niche = [item for item in gt_items if item not in self.pop_items]

            if gt_pop:
                pop_pos_len_list.append(len(gt_pop))
                pop_bool_rec_matrix.append([item in gt_pop for item in recommended_items])
            if gt_niche:
                niche_pos_len_list.append(len(gt_niche))
                niche_bool_rec_matrix.append([item in gt_niche for item in recommended_items])

        self._append_group_metrics(metric_dict, 'Pop', pop_pos_len_list, pop_bool_rec_matrix)
        self._append_group_metrics(metric_dict, 'Niche', niche_pos_len_list, niche_bool_rec_matrix)

    def _add_user_group_metrics(self, metric_dict, pos_len_list, bool_rec_matrix, eval_data):
        if self.warm_users is None:
            return

        eval_users = eval_data.get_eval_users()
        if isinstance(eval_users, torch.Tensor):
            eval_users = eval_users.cpu().numpy()
        else:
            eval_users = np.asarray(eval_users)

        is_warm_mask = np.asarray([user in self.warm_users for user in eval_users], dtype=bool)
        pos_len_array = np.asarray(pos_len_list)
        self._append_group_metrics(
            metric_dict,
            'Cold',
            pos_len_array[~is_warm_mask],
            bool_rec_matrix[~is_warm_mask],
        )
        self._append_group_metrics(
            metric_dict,
            'Warm',
            pos_len_array[is_warm_mask],
            bool_rec_matrix[is_warm_mask],
        )

    def _add_diversity_metrics(self, metric_dict, topk_index, eval_data):
        item_num = eval_data.dataset.item_num
        if item_num <= 0:
            return

        if self.pop_items is not None and self.pop_mask is None:
            self.pop_mask = np.zeros(item_num, dtype=bool)
            pop_indices = [int(item) for item in self.pop_items if 0 <= int(item) < item_num]
            self.pop_mask[pop_indices] = True

        for k in self.topk:
            rec_items = topk_index[:, :k].reshape(-1).astype(np.int64)
            rec_count = np.bincount(rec_items, minlength=item_num)
            metric_dict['Coverage@{}'.format(k)] = round(np.count_nonzero(rec_count) / item_num, 4)

            sorted_counts = np.sort(rec_count)
            sum_counts = sorted_counts.sum()
            if sum_counts > 0:
                index = np.arange(1, item_num + 1)
                gini = (2 * np.sum(index * sorted_counts)) / (item_num * sum_counts) - (item_num + 1) / item_num
                metric_dict['Gini@{}'.format(k)] = round(gini, 4)
            else:
                metric_dict['Gini@{}'.format(k)] = 0.0

            active_counts = [count for _, count in Counter(rec_items.tolist()).items()]
            if active_counts:
                metric_dict['Gini2@{}'.format(k)] = round(cal_gini(active_counts), 4)
                metric_dict['Coverage2@{}'.format(k)] = round(len(active_counts) / item_num, 4)
            else:
                metric_dict['Gini2@{}'.format(k)] = 0.0
                metric_dict['Coverage2@{}'.format(k)] = 0.0

            if self.pop_mask is not None and rec_items.size > 0:
                tail_pct = (~self.pop_mask[rec_items]).sum() / rec_items.size
                metric_dict['Tail%@{}'.format(k)] = round(tail_pct, 4)

    def _add_popularity_slice_metrics(self, metric_dict, pos_items, topk_index, eval_data):
        if not PopularitySliceEvaluator.enabled(self.config):
            return
        train_dataset_id = id(eval_data.additional_dataset)
        if self.pop_slice_evaluator is None or self.pop_slice_train_dataset_id != train_dataset_id:
            self.pop_slice_evaluator = PopularitySliceEvaluator(self.config, eval_data)
            self.pop_slice_train_dataset_id = train_dataset_id
        self.pop_slice_evaluator.add_metrics(
            metric_dict,
            topk_index,
            pos_items,
            eval_data.get_eval_users(),
            self.topk,
        )

    def _append_group_metrics(self, metric_dict, prefix, pos_len_list, bool_rec_matrix):
        if len(pos_len_list) == 0:
            return

        result_list = self._calculate_metrics(np.asarray(pos_len_list), np.asarray(bool_rec_matrix))
        for metric, value in zip(self.metrics, result_list):
            metric_name = topk_metrics.get(metric, metric)
            for k in self.topk:
                metric_dict['{}_{}@{}'.format(prefix, metric_name, k)] = round(value[k - 1], 4)

    def _check_args(self):
        # Check metrics
        if isinstance(self.metrics, (str, list)):
            if isinstance(self.metrics, str):
                self.metrics = [self.metrics]
        else:
            raise TypeError('metrics must be str or list')

        # Convert metric to lowercase
        for m in self.metrics:
            if m.lower() not in topk_metrics:
                raise ValueError("There is no user grouped topk metric named {}!".format(m))
        self.metrics = [metric.lower() for metric in self.metrics]

        # Check topk:
        if isinstance(self.topk, (int, list)):
            if isinstance(self.topk, int):
                self.topk = [self.topk]
            for topk in self.topk:
                if topk <= 0:
                    raise ValueError(
                        'topk must be a positive integer or a list of positive integers, but get `{}`'.format(topk))
        else:
            raise TypeError('The topk must be a integer, list')

    def _calculate_metrics(self, pos_len_list, topk_index):
        """integrate the results of each batch and evaluate the topk metrics by users

        Args:
            pos_len_list (list): a list of users' positive items
            topk_index (np.ndarray): a matrix which contains the index of the topk items for users
        Returns:
            np.ndarray: a matrix which contains the metrics result
        """
        result_list = []
        for metric in self.metrics:
            metric_fuc = metrics_dict[metric.lower()]
            result = metric_fuc(topk_index, pos_len_list)
            result_list.append(result)
        return np.stack(result_list, axis=0)

    def __str__(self):
        mesg = 'The TopK Evaluator Info:\n' + '\tMetrics:[' + ', '.join(
            [topk_metrics[metric.lower()] for metric in self.metrics]) \
               + '], TopK:[' + ', '.join(map(str, self.topk)) + ']'
        return mesg
