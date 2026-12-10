import logging
import os
import random
from pathlib import Path

import numpy as np
import pandas as pd

from immuneML.data_model.datasets.Dataset import Dataset
from immuneML.data_model.datasets.ElementDataset import ElementDataset, ReceptorDataset
from immuneML.data_model.datasets.RepertoireDataset import RepertoireDataset
from immuneML.hyperparameter_optimization.config.ManualSplitConfig import ManualSplitConfig
from immuneML.util.ReflectionHandler import ReflectionHandler
from immuneML.workflows.steps.data_splitter.DataSplitterParams import DataSplitterParams
from immuneML.workflows.steps.data_splitter.Util import Util


class ManualSplitter:

    @staticmethod
    def split_dataset(input_params: DataSplitterParams):
        if isinstance(input_params.dataset, (RepertoireDataset, ElementDataset)):
            return ManualSplitter._split_dataset(input_params)
        else:
            raise ValueError(f"DataSplitter: dataset is unexpected class: {type(input_params.dataset).__name__}, "
                             f"expected one of {str(ReflectionHandler.all_nonabstract_subclass_basic_names(Dataset, '', 'dataset/'))[1:-1]}")

    @staticmethod
    def _split_dataset(input_params):
        id_columns = ManualSplitter._get_id_columns(input_params.dataset)

        manual_config = input_params.split_config.manual_config
        if manual_config.previous_result_path is not None:
            metadata_paths = ManualSplitter._find_previous_splits(Path(manual_config.previous_result_path), id_columns)
        else:
            metadata_paths = manual_config.get_metadata_paths()

        input_params = ManualSplitter._update_split_count(input_params, len(metadata_paths))
        train_datasets, test_datasets = [], []

        for split_index, (train_metadata_path, test_metadata_path) in enumerate(metadata_paths):
            train_datasets.append(ManualSplitter._make_subset(input_params, train_metadata_path, Dataset.TRAIN, id_columns,
                                                              split_index))
            test_datasets.append(ManualSplitter._make_subset(input_params, test_metadata_path, Dataset.TEST, id_columns,
                                                             split_index))

        return train_datasets, test_datasets

    @staticmethod
    def _find_previous_splits(result_path: Path, id_columns: dict) -> list:
        """
        Finds the splits of a previous TrainMLModel run that apply to the dataset being split: the assessment splits if
        the dataset is the full dataset of that run, or the selection splits of the assessment split whose training set
        consists of exactly the examples in the dataset.
        """
        assessment_paths = ManualSplitConfig.find_split_paths(result_path)
        assert len(assessment_paths) > 0, f"{ManualSplitter.__name__}: no split_<i> folders found in {result_path}."

        first_train, first_test = assessment_paths[0]
        col_name, train_ids = ManualSplitter._read_ids(first_train, id_columns)
        _, test_ids = ManualSplitter._read_ids(first_test, id_columns)
        if train_ids | test_ids == set(id_columns[col_name]()):
            return assessment_paths

        for index, (train_path, _) in enumerate(assessment_paths):
            col_name, train_ids = ManualSplitter._read_ids(train_path, id_columns)
            if train_ids == set(id_columns[col_name]()):
                selection_folders = [folder for folder in (result_path / f"split_{index + 1}").glob("selection_*")
                                     if folder.is_dir()]
                assert len(selection_folders) == 1, \
                    f"{ManualSplitter.__name__}: expected one selection_* folder in {result_path / f'split_{index + 1}'}, " \
                    f"found {[folder.name for folder in selection_folders]}."
                return ManualSplitConfig.find_split_paths(selection_folders[0])

        raise AssertionError(f"{ManualSplitter.__name__}: the examples in the dataset do not match the full dataset or the "
                             f"training set of any assessment split in {result_path}. The previous result has to come from "
                             f"a run on the same dataset.")

    @staticmethod
    def _update_split_count(input_params: DataSplitterParams, split_count: int) -> DataSplitterParams:
        # with previous_result_path, the split count is known only once the matching splits are found
        if len(input_params.paths) != split_count:
            input_params.split_config.split_count = split_count
            input_params.split_count = split_count
            base_path = input_params.paths[0].parent
            input_params.paths = [base_path / f"split_{i + 1}" for i in range(split_count)]
        return input_params

    @staticmethod
    def _get_id_columns(dataset: Dataset) -> dict:
        """
        Returns the columns that can be used to match examples, in order of preference, each mapped to a function
        returning the corresponding identifiers of the examples in the dataset (as strings, in dataset order).
        """
        example_ids = lambda: [str(example_id) for example_id in dataset.get_example_ids()]
        if isinstance(dataset, RepertoireDataset):
            id_columns = {}
            if 'subject_id' in dataset.get_metadata_fields():
                id_columns['subject_id'] = lambda: [str(subject_id) for subject_id in dataset.get_metadata(["subject_id"])["subject_id"]]
            id_columns['identifier'] = example_ids
            return id_columns
        else:
            id_column = 'cell_id' if isinstance(dataset, ReceptorDataset) else 'sequence_id'
            return {'example_id': example_ids, id_column: example_ids}

    @staticmethod
    def _make_subset(input_params, metadata_path, dataset_type, id_columns: dict, split_index: int = 0):
        col_name, ids_of_interest = ManualSplitter._read_ids(metadata_path, id_columns, dataset_type)
        example_ids = id_columns[col_name]()
        ManualSplitter._check_unique_count(example_ids, input_params.dataset, col_name)

        indices = [i for i in range(len(example_ids)) if example_ids[i] in ids_of_interest]
        random.shuffle(indices)

        logging.info(f"{ManualSplitter.__name__}: Making {dataset_type} dataset subset with {len(indices)} elements.")

        assert len(indices) > 0, f"{ManualSplitter.__name__}: none of the examples listed in {metadata_path} were found " \
                                 f"in dataset {input_params.dataset.name} (matched on '{col_name}')."

        return Util.make_dataset(input_params.dataset, indices, input_params, split_index, dataset_type)

    @staticmethod
    def _check_unique_count(example_ids: list, dataset, col_name: str):
        unique_example_count = np.unique(example_ids).shape[0]
        assert len(example_ids) == unique_example_count, f"DataSplitter: there are {len(example_ids)} elements, but {unique_example_count} " \
                                                         f"unique values of '{col_name}'. Check the metadata for the original dataset {dataset.name}."

    @staticmethod
    def _read_ids(metadata_path, id_columns: dict, dataset_type: str = "") -> tuple:
        sep = "\t" if str(metadata_path).endswith(".tsv") else ","
        metadata_df = pd.read_csv(metadata_path, sep=sep)
        col_name = next((col for col in id_columns if col in metadata_df), None)
        assert col_name is not None, f"DataSplitter: {dataset_type} metadata {os.path.basename(metadata_path)} is missing a column " \
                                     f"for matching examples when splitting to train and test data; expected one of {list(id_columns)}."
        return col_name, set(metadata_df[col_name].astype(str).values.tolist())
