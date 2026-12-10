import os
import shutil
from unittest import TestCase

import pandas as pd
import yaml

from immuneML.app.ImmuneMLApp import ImmuneMLApp
from immuneML.caching.CacheType import CacheType
from immuneML.environment.Constants import Constants
from immuneML.environment.EnvironmentSettings import EnvironmentSettings
from immuneML.util.PathBuilder import PathBuilder


class TestCVSplitVariants(TestCase):

    def setUp(self) -> None:
        os.environ[Constants.CACHE_TYPE] = CacheType.TEST.name

    def build_specs(self, path) -> dict:
        train_metadata_df = pd.DataFrame({"subject_id": [f"rep_{i}" for i in range(35)]})
        train_metadata_df.to_csv(path / "train.csv")
        train_metadata_df = pd.DataFrame({"subject_id": [f"rep_{i}" for i in range(36, 50)]})
        train_metadata_df.to_csv(path / "test.csv")
        return {
            "definitions": {
                "datasets": {
                    "d1": {
                        "format": "RandomRepertoireDataset",
                        "params": {
                            "repertoire_count": 50,
                            "result_path": str(path),
                            "labels": {
                                "cmv": {
                                    True: 0.5,
                                    False: 0.5
                                }
                            }
                        }
                    }
                },
                "encodings": {
                    "kmer_freq": {
                        "KmerFrequency": {
                            "k": 3,
                            "sequence_encoding": "continuous_kmer",
                            "normalization_type": "relative_frequency",
                            "reads": "unique"
                        }
                    }
                },
                "ml_methods": {
                    "logistic_regression": {
                        "LogisticRegression": {
                            "C": 100,
                            "penalty": "l1"
                        }
                    }
                },

            },
            "instructions": {
                "train_test_instruction": {
                    "type": "TrainMLModel",
                    "settings": [
                        {
                            "encoding": "kmer_freq",
                            "ml_method": "logistic_regression"
                        }
                    ],
                    "selection": {
                        "split_strategy": "random",
                        "split_count": 1,
                        "training_percentage": 0.7,
                    },
                    "assessment": {
                        "split_strategy": "manual",
                        "manual_config": {
                            "train_metadata_path": str(path / "train.csv"),
                            'test_metadata_path': str(path / "test.csv")
                        }
                    },
                    "labels": ["cmv"],
                    "dataset": "d1",
                    "strategy": "GridSearch",
                    "metrics": ["accuracy"],
                    "number_of_processes": 4,
                    "reports": None,
                    "optimization_metric": "balanced_accuracy",
                    "refit_optimal_model": False,
                }
            }
        }

    def test_dataset_generation(self):

        path = PathBuilder.remove_old_and_build(EnvironmentSettings.tmp_test_path / "cv_split_variant/")
        repertoire_specs = self.build_specs(path)

        specs_filename = path / "specs.yaml"
        with open(specs_filename, "w") as file:
            yaml.dump(repertoire_specs, file)

        app = ImmuneMLApp(specs_filename, path / "result/")
        app.run()

        shutil.rmtree(path)

    def test_splits_from_previous_result(self):

        path = PathBuilder.remove_old_and_build(EnvironmentSettings.tmp_test_path / "cv_split_variant_previous_result/")

        # first run: k-fold assessment and a different k-fold selection within each assessment split
        specs = self.build_specs(path)
        instruction = specs["instructions"]["train_test_instruction"]
        instruction["assessment"] = {"split_strategy": "k_fold", "split_count": 3}
        instruction["selection"] = {"split_strategy": "k_fold", "split_count": 2}
        self._run(specs, path / "first_specs.yaml", path / "first_result/")

        # second run: reuse all splits from the first run
        previous_result_path = str(path / "first_result/train_test_instruction")
        specs = self.build_specs(path)
        specs["definitions"]["datasets"]["d1"]["params"]["result_path"] = str(path / "second_dataset")
        instruction = specs["instructions"]["train_test_instruction"]
        instruction["assessment"] = {"split_strategy": "manual", "manual_config": {"previous_result_path": previous_result_path}}
        instruction["selection"] = {"split_strategy": "manual", "manual_config": {"previous_result_path": previous_result_path}}
        self._run(specs, path / "second_specs.yaml", path / "second_result/")

        first_path, second_path = path / "first_result/train_test_instruction", path / "second_result/train_test_instruction"
        for outer_index in range(3):
            for dataset_type in ["train", "test"]:
                self._assert_same_subjects(first_path / f"split_{outer_index + 1}/datasets/{dataset_type}/{dataset_type}_metadata.csv",
                                           second_path / f"split_{outer_index + 1}/datasets/{dataset_type}/{dataset_type}_metadata.csv")
                for inner_index in range(2):
                    inner_path = f"split_{inner_index + 1}/datasets/{dataset_type}/{dataset_type}_metadata.csv"
                    self._assert_same_subjects(first_path / f"split_{outer_index + 1}/selection_k_fold/{inner_path}",
                                               second_path / f"split_{outer_index + 1}/selection_manual/{inner_path}")

        shutil.rmtree(path)

    def _run(self, specs: dict, specs_filename, result_path):
        with open(specs_filename, "w") as file:
            yaml.dump(specs, file)
        ImmuneMLApp(specs_filename, result_path).run()

    def _assert_same_subjects(self, first_file, second_file):
        self.assertEqual(sorted(pd.read_csv(first_file)["subject_id"]), sorted(pd.read_csv(second_file)["subject_id"]))
