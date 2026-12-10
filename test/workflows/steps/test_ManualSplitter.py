import os
import shutil
from unittest import TestCase

import pandas as pd

from immuneML.environment.EnvironmentSettings import EnvironmentSettings
from immuneML.hyperparameter_optimization.config.ManualSplitConfig import ManualSplitConfig
from immuneML.hyperparameter_optimization.config.SplitConfig import SplitConfig
from immuneML.hyperparameter_optimization.config.SplitType import SplitType
from immuneML.simulation.dataset_generation.RandomDatasetGenerator import RandomDatasetGenerator
from immuneML.util.PathBuilder import PathBuilder
from immuneML.workflows.steps.data_splitter.DataSplitterParams import DataSplitterParams
from immuneML.workflows.steps.data_splitter.ManualSplitter import ManualSplitter


class TestManualSplitter(TestCase):
    def test__split_repertoire_dataset(self):
        path = PathBuilder.build(EnvironmentSettings.tmp_test_path / "manual_splitter/")
        dataset = RandomDatasetGenerator.generate_repertoire_dataset(10, {4: 1}, {3: 1}, {}, path)

        train_metadata = pd.DataFrame({"subject_id": ["rep_1", "rep_2", "rep_4", "rep_5", "rep_9", "rep_7"]})
        train_metadata.to_csv(path / "train.csv")

        test_metadata = pd.DataFrame({"subject_id": ["rep_0", "rep_3", "rep_6", "rep_8"]})
        test_metadata.to_csv(path / "test.csv")

        train_datasets, test_datasets = ManualSplitter.split_dataset(
            DataSplitterParams(dataset, SplitType.MANUAL, split_count=1, paths=[path / 'result/'],
                               split_config=SplitConfig(manual_config=ManualSplitConfig(path / "train.csv",
                                                                                        path / "test.csv"),
                                                        split_count=1, split_strategy=SplitType.MANUAL)))

        self.assertEqual(1, len(train_datasets))
        self.assertEqual(1, len(test_datasets))
        self.assertEqual(6, train_datasets[0].get_example_count())
        self.assertEqual(4, test_datasets[0].get_example_count())
        self.assertTrue(all(subject_id in ["rep_1", "rep_2", "rep_4", "rep_5", "rep_9", "rep_7"]
                            for subject_id in train_datasets[0].get_metadata(["subject_id"])["subject_id"]))
        self.assertTrue(all(subject_id in ["rep_0", "rep_3", "rep_6", "rep_8"]
                            for subject_id in test_datasets[0].get_metadata(["subject_id"])["subject_id"]))
        self.assertTrue(os.path.isfile(train_datasets[0].metadata_file))
        self.assertTrue(os.path.isfile(test_datasets[0].metadata_file))

        shutil.rmtree(path)

    def test__split_repertoire_dataset_multiple_splits(self):
        path = PathBuilder.remove_old_and_build(EnvironmentSettings.tmp_test_path / "manual_splitter_multiple/")
        dataset = RandomDatasetGenerator.generate_repertoire_dataset(10, {4: 1}, {3: 1}, {}, path)

        folds = [[f"rep_{i}" for i in range(5)], [f"rep_{i}" for i in range(5, 10)]]
        for index, fold in enumerate(folds):
            pd.DataFrame({"subject_id": folds[1 - index]}).to_csv(path / f"train_{index}.csv")
            pd.DataFrame({"subject_id": fold}).to_csv(path / f"test_{index}.csv")

        manual_config = ManualSplitConfig([path / "train_0.csv", path / "train_1.csv"], [path / "test_0.csv", path / "test_1.csv"])
        self.assertEqual(2, manual_config.get_split_count())

        train_datasets, test_datasets = ManualSplitter.split_dataset(
            DataSplitterParams(dataset, SplitType.MANUAL, split_count=2, paths=[path / 'result/split_1', path / 'result/split_2'],
                               split_config=SplitConfig(manual_config=manual_config, split_count=2, split_strategy=SplitType.MANUAL)))

        self.assertEqual(2, len(train_datasets))
        for index, fold in enumerate(folds):
            self.assertEqual(sorted(fold), sorted(test_datasets[index].get_metadata(["subject_id"])["subject_id"]))
            self.assertEqual(sorted(folds[1 - index]), sorted(train_datasets[index].get_metadata(["subject_id"])["subject_id"]))
            self.assertTrue(str(path / f'result/split_{index + 1}') in str(test_datasets[index].metadata_file))

        shutil.rmtree(path)

    def test__split_element_datasets_from_exported_subsets(self):
        path = PathBuilder.remove_old_and_build(EnvironmentSettings.tmp_test_path / "manual_splitter_element/")

        datasets = [RandomDatasetGenerator.generate_sequence_dataset(10, {4: 1}, {}, path / "sequence"),
                    RandomDatasetGenerator.generate_receptor_dataset(10, {4: 1}, {3: 1}, {}, path / "receptor")]

        for dataset in datasets:
            # subsets as exported by a previous run, given as AIRR tsv files without an example_id column
            old_train = dataset.make_subset(list(range(6)), PathBuilder.build(path / dataset.name / "old/train"), "train")
            old_test = dataset.make_subset(list(range(6, 10)), PathBuilder.build(path / dataset.name / "old/test"), "test")

            train_datasets, test_datasets = ManualSplitter.split_dataset(
                DataSplitterParams(dataset, SplitType.MANUAL, split_count=1, paths=[path / dataset.name / 'result/'],
                                   split_config=SplitConfig(manual_config=ManualSplitConfig(old_train.filename, old_test.filename),
                                                            split_count=1, split_strategy=SplitType.MANUAL)))

            example_ids = dataset.get_example_ids()
            self.assertEqual(sorted(example_ids[:6]), sorted(train_datasets[0].get_example_ids()))
            self.assertEqual(sorted(example_ids[6:]), sorted(test_datasets[0].get_example_ids()))

        shutil.rmtree(path)

    def test__split_repertoire_dataset_on_identifier(self):
        path = PathBuilder.remove_old_and_build(EnvironmentSettings.tmp_test_path / "manual_splitter_identifier/")
        dataset = RandomDatasetGenerator.generate_repertoire_dataset(10, {4: 1}, {3: 1}, {}, path)

        # files without subject_id: examples are matched on the repertoire identifier
        identifiers = dataset.get_example_ids()
        pd.DataFrame({"identifier": identifiers[:6]}).to_csv(path / "train.csv", index=False)
        pd.DataFrame({"identifier": identifiers[6:]}).to_csv(path / "test.csv", index=False)

        train_datasets, test_datasets = ManualSplitter.split_dataset(
            DataSplitterParams(dataset, SplitType.MANUAL, split_count=1, paths=[path / 'result/split_1'],
                               split_config=SplitConfig(manual_config=ManualSplitConfig(path / "train.csv", path / "test.csv"),
                                                        split_count=1, split_strategy=SplitType.MANUAL)))

        self.assertEqual(sorted(identifiers[:6]), sorted(train_datasets[0].get_example_ids()))
        self.assertEqual(sorted(identifiers[6:]), sorted(test_datasets[0].get_example_ids()))

        shutil.rmtree(path)
