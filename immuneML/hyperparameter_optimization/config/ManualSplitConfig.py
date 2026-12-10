from dataclasses import dataclass
from pathlib import Path
from typing import Union, List, Tuple

from immuneML.util.ParameterValidator import ParameterValidator


@dataclass
class ManualSplitConfig:
    """
    Defines train and test examples for manual splits in one of two ways:

    - train_metadata_path and test_metadata_path: each is one path (a single train/test split) or a list of paths of the
      same length (one split per list entry, e.g., k folds),

    - previous_result_path: path to the output of a previous TrainMLModel instruction; the splits made there are reused.
      The same path can be used for both assessment and selection: the matching splits are found from the examples in
      the dataset that is being split (see ManualSplitter).
    """

    train_metadata_path: Union[Path, List[Path]] = None
    test_metadata_path: Union[Path, List[Path]] = None
    previous_result_path: Path = None

    def __post_init__(self):
        # a single path defines one split; store it as a list so that one and multiple splits are handled the same way
        if self.train_metadata_path is not None and not isinstance(self.train_metadata_path, list):
            self.train_metadata_path = [self.train_metadata_path]
        if self.test_metadata_path is not None and not isinstance(self.test_metadata_path, list):
            self.test_metadata_path = [self.test_metadata_path]

    def get_split_count(self) -> int:
        if self.previous_result_path is not None:
            return len(ManualSplitConfig.find_split_paths(Path(self.previous_result_path)))
        return len(self.train_metadata_path)

    def get_metadata_paths(self) -> List[Tuple[Path, Path]]:
        return [(Path(train_path), Path(test_path))
                for train_path, test_path in zip(self.train_metadata_path, self.test_metadata_path)]

    @staticmethod
    def find_split_paths(folder: Path) -> List[Tuple[Path, Path]]:
        """Returns (train, test) subset files from folder/split_<i>/datasets/{train,test}/ as written by TrainMLModel."""
        split_folders = sorted([split_folder for split_folder in folder.glob("split_*") if split_folder.is_dir()],
                               key=lambda split_folder: int(split_folder.name.split("_")[-1]))
        return [(ManualSplitConfig._find_subset_file(split_folder / "datasets/train", "train"),
                 ManualSplitConfig._find_subset_file(split_folder / "datasets/test", "test"))
                for split_folder in split_folders]

    @staticmethod
    def _find_subset_file(folder: Path, dataset_type: str) -> Path:
        # repertoire datasets: <type>_metadata.csv; sequence and receptor datasets: a single AIRR .tsv file
        metadata_file = folder / f"{dataset_type}_metadata.csv"
        if metadata_file.is_file():
            return metadata_file
        tsv_files = list(folder.glob("*.tsv"))
        assert len(tsv_files) == 1, f"{ManualSplitConfig.__name__}: expected {metadata_file.name} or a single .tsv file " \
                                    f"in {folder}, found {[file.name for file in folder.glob('*')] if folder.is_dir() else 'no folder'}."
        return tsv_files[0]

    @staticmethod
    def parse(specs: dict, location: str) -> 'ManualSplitConfig':
        assert isinstance(specs, dict), f"{location}: manual_config has to be defined when split_strategy is manual, " \
                                        f"got {specs} instead."
        ParameterValidator.assert_keys(keys=specs.keys(),
                                       valid_keys=["train_metadata_path", "test_metadata_path", "previous_result_path"],
                                       location=location, parameter_name="manual_config", exclusive=False)

        if "previous_result_path" in specs:
            assert len(specs) == 1, f"{location}: previous_result_path cannot be combined with train_metadata_path and " \
                                    f"test_metadata_path in manual_config."
            config = ManualSplitConfig(previous_result_path=Path(specs["previous_result_path"]))
            assert config.get_split_count() > 0, \
                f"{location}: no split_<i> folders found in previous_result_path {config.previous_result_path}; it " \
                f"should be the output folder of a previous TrainMLModel instruction."
            return config

        ParameterValidator.assert_keys(keys=specs.keys(), valid_keys=["train_metadata_path", "test_metadata_path"],
                                       location=location, parameter_name="manual_config", exclusive=True)

        config = ManualSplitConfig(train_metadata_path=specs["train_metadata_path"],
                                   test_metadata_path=specs["test_metadata_path"])

        assert len(config.train_metadata_path) == len(config.test_metadata_path) > 0, \
            f"{location}: train_metadata_path and test_metadata_path have to be either single paths or lists of " \
            f"paths of the same non-zero length, got {specs['train_metadata_path']} and {specs['test_metadata_path']}."

        for train_path, test_path in config.get_metadata_paths():
            ParameterValidator.assert_valid_tabular_file(train_path, location=location, parameter_name="train_metadata_path")
            ParameterValidator.assert_valid_tabular_file(test_path, location=location, parameter_name="test_metadata_path")

        return config
