from immuneML.hyperparameter_optimization.config.GroupKFoldConfig import GroupKFoldConfig
from immuneML.hyperparameter_optimization.config.LeaveOneOutConfig import LeaveOneOutConfig
from immuneML.hyperparameter_optimization.config.ManualSplitConfig import ManualSplitConfig
from immuneML.hyperparameter_optimization.config.ReportConfig import ReportConfig
from immuneML.hyperparameter_optimization.config.SplitType import SplitType
from immuneML.hyperparameter_optimization.config.StratifiedKFoldConfig import StratifiedKFoldConfig
from scripts.specification_util import update_docs_per_mapping


class SplitConfig:
    """

    **SplitConfig**

    SplitConfig describes how to split the data for cross-validation. It allows for the following combinations:

    - loocv (leave-one-out cross-validation)

    - k_fold (k-fold cross-validation)

    - stratified_k_fold (stratified k-fold cross-validation that can be used when immuneML is used for single-label
      classification, see `this documentation <https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedKFold.html>`_ for more details on how this is implemented)

    - random (Monte Carlo cross-validation - randomly splitting the dataset to training and test datasets)

    - manual (train and test dataset are explicitly specified by providing metadata files for the two datasets)

    - leave_one_out_stratification (leave-one-out CV where one refers to a specific parameter, e.g. if subject is known
      in a receptor dataset, it is possible to have leave-subject-out CV; or if a dataset contains multiple batches, it
      is possible to split evaluation by batch).

    - group_k_fold (k-fold cross-validation over groups of examples defined by a metadata field, e.g. study or
      epitope: each group is held out as a whole in exactly one fold, so the test set only contains groups that are
      not in the training set)

    **Specification arguments:**

    - split_strategy (SplitType): one of the types of cross-validation listed above (`LOOCV`, `K_FOLD`, `STRATIFIED_K_FOLD`, `MANUAL`, `LEAVE_ONE_OUT_STRATIFICATION`, `GROUP_K_FOLD` or `RANDOM`)

    - split_count (int): if split_strategy is `K_FOLD`, `STRATIFIED_K_FOLD` or `GROUP_K_FOLD`, then this defined how many splits to make (K), if split_strategy is RANDOM, split_count defines how many random splits to make, resulting in split_count training/test dataset pairs, or if split_strategy is `LOOCV`, `MANUAL` or `LEAVE_ONE_OUT_STRATIFICATION`, split_count does not need to be specified.

    - training_percentage: if split_strategy is RANDOM, this defines which portion of the original dataset to use for creating the training dataset; for other values of split_strategy, this parameter is not used.

    - reports (ReportConfig): defines which reports to execute on which datasets or settings. See ReportConfig for more details.

    - manual_config (:py:obj:`~immuneML.hyperparameter_optimization.config.ManualSplitConfig.ManualSplitConfig`): if split strategy is
      `MANUAL`, this config defines the splits in one of two ways, and split_count is set from it:

      - `train_metadata_path` and `test_metadata_path`: paths to files listing the train and test examples. Each can be one path
        (one split) or a list of paths of the same length (one split per entry). For repertoire datasets, examples are matched on
        "subject_id" if it is present in both the original dataset metadata and the files, and otherwise on "identifier" (the
        repertoire identifier, which is included in the metadata files that immuneML exports). For receptor and sequence datasets, the files
        need an "example_id" column, which is mapped to 'sequence_id' (sequence datasets) or 'cell_id' (receptor datasets); if it is
        missing, the 'sequence_id' or 'cell_id' column is used directly. The files can be .csv or .tsv, so the train and test subsets
        that immuneML exports for each split (metadata .csv for repertoires, AIRR .tsv for sequences and receptors) can be used as they
        are. In the TrainMLModel instruction, a manual `selection` split is applied to the training set of each assessment split: only
        the listed examples that are also in that training set are used.

      - `previous_result_path` (instead of the two above): the output folder of a previous TrainMLModel instruction on the same dataset
        (the folder that contains split_1, split_2, ...), to reuse all of its splits, including a different set of selection splits for
        each assessment split. Set it to the same folder under both `assessment` and `selection`. The splits that apply are found from
        the examples in the dataset being split: the assessment splits of the previous run for the full dataset, and, for each training
        set, the selection splits of the assessment split with the same training examples.

      If split strategy is anything other than `MANUAL`, this field has no effect and can be omitted.

    - leave_one_out_config (:py:obj:`~immuneML.hyperparameter_optimization.config.LeaveOneOutConfig.LeaveOneOutConfig`): if split strategy is
      `LEAVE_ONE_OUT_STRATIFICATION`, this config describes which parameter to use for stratification thus making a list of train/test dataset
      combinations in which in the test set there are examples with only one value of the specified parameter. `leave_one_out_config` argument
      accepts two inputs: `parameter` which is the name of the parameter to use for stratification and `min_count` which defines the minimum
      number of examples that can be present in the test dataset. This type of generating train and test datasets is only supported for receptor
      and sequence datasets so far. If split strategy is anything else, this field has no effect and can be omitted.

    - stratified_k_fold_config (:py:obj:`~immuneML.hyperparameter_optimization.config.StratifiedKFoldConfig.StratifiedKFoldConfig`): if split
      strategy is `STRATIFIED_K_FOLD`, this optional config can be used to stratify the folds by a metadata field other than the prediction
      label -- useful, for instance, when the negative class has internal structure (e.g., a subtype or batch) that should be preserved
      across folds. It accepts one input: `stratification_label`, the name of the metadata field to stratify by (it does not need to be
      defined as a `Label` used for prediction). If `stratified_k_fold_config` is not specified, or `stratification_label` is not set within
      it, stratification falls back to the prediction label, as before. If split strategy is anything other than `STRATIFIED_K_FOLD`, this
      field has no effect and can be omitted.

    - group_k_fold_config (:py:obj:`~immuneML.hyperparameter_optimization.config.GroupKFoldConfig.GroupKFoldConfig`): if split strategy is
      `GROUP_K_FOLD`, this config defines the groups. It accepts the following inputs:

      - `group_label` (required unless `similarity` is set): the name of the metadata field that defines the groups
        (e.g., `study_id`), or a list of fields, in which case a group is one combination of their values (e.g.,
        `[v_call, j_call]`), named by joining the values with `|` (e.g., `TRBV2|TRBJ2-2`, which is also how such a
        group is listed in `train_only_groups`).

      - `delimiter` (optional): if set, the value of `group_label` is split on it, so that one example can belong to
        several groups (e.g., a receptor reported by several studies, stored as `study1;study2`). Such an example is in
        the test set of a fold only if all of its groups are held out in that fold, in the training set only if none
        of them are, and is left out of that split otherwise. If not set, every example belongs to exactly one group.

      - `train_only_groups` (optional): a list of groups that are never held out and are always in the training set,
        e.g. a study that is so large that holding it out would leave too little data for training.

      - `similarity` (instead of `group_label`, for sequence and receptor datasets): the groups are the connected
        components of the examples, where two examples are joined when they are within `max_edit_distance` (1 or 2)
        differences of each other, computed with CompAIRR on the amino acid sequences, ignoring genes. No test example
        is then that close to any training example, so near-identical sequences cannot end up on both sides. It takes
        `max_edit_distance` (required), `indels` (whether one difference at distance 1 may be an insertion or
        deletion, default false), `region_type` (default IMGT_CDR3), `chains` (receptor datasets only: which chains to
        compare, e.g. [TRB]; by default all, and two receptors are joined only if every compared chain is within the
        distance, so comparing fewer chains gives larger groups), `compairr_path` and `threads` (default 4).
        `delimiter` and `train_only_groups` cannot be used with it. For repertoire datasets, use `group_label` (e.g.
        subject) instead.

      The remaining groups are shuffled and assigned to the K folds so that the folds have as similar a number of
      examples as possible, so each held-out group is in the test set of exactly one split. If split strategy is
      anything other than `GROUP_K_FOLD`, this field has no effect and can be omitted.

    **YAML specification:**

    .. indent with spaces
    .. code-block:: yaml

        # as a part of a TrainMLModel instruction, defining the outer (assessment) loop of nested cross-validation:
        assessment: # outer loop of nested CV
            split_strategy: random # perform Monte Carlo CV (randomly split the data into train and test)
            split_count: 5 # how many train/test datasets to generate
            training_percentage: 0.7 # what percentage of the original data should be used for the training set
            reports: # reports to execute on training/test datasets, encoded datasets and trained ML methods
                data_splits: # list of data reports to execute on training/test datasets (before they are encoded)
                    - rep1
                encoding: # list of encoding reports to execute on encoded training/test datasets
                    - rep2
                models: # list of ML model reports to execute on the trained classifiers in the assessment loop
                    - rep3

        # as a part of a TrainMLModel instruction, defining the inner (selection) loop of nested cross-validation:
        selection: # inner loop of nested CV
            split_strategy: leave_one_out_stratification
            leave_one_out_config: # perform leave-(subject)-out CV
                parameter: subject # which parameter to use for splitting, must be present in the metadata for each example
                min_count: 1 # what is the minimum number of examples with unique value of the parameter specified above for the analysis to be valid
            reports: # reports to execute on training/test datasets, encoded datasets and trained ML methods
                data_splits: # list of data reports to execute on training/test datasets (before they are encoded)
                    - rep1
                encoding: # list of encoding reports to execute on encoded training/test datasets
                    - rep2
                encoding: # list of ML model reports to execute the trained classifiers in the selection loop
                    - rep3

        # as a part of a TrainMLModel instruction, using stratified k-fold CV, stratified by a field other than the prediction label:
        assessment: # outer loop of nested CV
            split_strategy: stratified_k_fold
            split_count: 5
            stratified_k_fold_config: # optional; if omitted, stratification is done on the prediction label
                stratification_label: subtype # metadata field to stratify by; does not have to be a prediction label

        # as a part of a TrainMLModel instruction, holding out whole studies, except one that always stays in training:
        assessment: # outer loop of nested CV
            split_strategy: group_k_fold
            split_count: 3
            group_k_fold_config:
                group_label: study_id # metadata field that defines the groups
                delimiter: ';' # optional; an example can belong to several groups, e.g. study1;study2
                train_only_groups: [study1] # optional; groups that are never held out

        # as a part of a TrainMLModel instruction, reusing all assessment and selection splits of a previous TrainMLModel run on the same dataset:
        assessment:
            split_strategy: manual
            manual_config:
                previous_result_path: previous_output/train_ml_instruction # output folder of the previous instruction
        selection:
            split_strategy: manual
            manual_config:
                previous_result_path: previous_output/train_ml_instruction

        # holding out groups of similar sequences, so that no test sequence is within one edit of a training sequence:
        assessment:
            split_strategy: group_k_fold
            split_count: 5
            group_k_fold_config:
                similarity:
                    max_edit_distance: 1
                    indels: true # optional, one difference may be an insertion or deletion
                    region_type: IMGT_CDR3 # optional
                    compairr_path: /path/to/compairr # optional

    """

    def __init__(self, split_strategy: SplitType, split_count: int, training_percentage: float = None, reports: ReportConfig = None,
                 manual_config: ManualSplitConfig = None, leave_one_out_config: LeaveOneOutConfig = None,
                 stratified_k_fold_config: StratifiedKFoldConfig = None, group_k_fold_config: GroupKFoldConfig = None):
        self.split_strategy = split_strategy
        self.split_count = split_count
        self.training_percentage = training_percentage
        self.reports = reports if reports is not None else ReportConfig()
        self.manual_config = manual_config
        self.leave_one_out_config = leave_one_out_config
        self.stratified_k_fold_config = stratified_k_fold_config
        self.group_k_fold_config = group_k_fold_config

    def __str__(self):
        desc = ""
        if self.split_strategy == SplitType.K_FOLD:
            desc = f"{self.split_count}-fold CV"
        elif self.split_strategy == SplitType.RANDOM:
            desc = f"{self.split_count}-fold MC CV (training percentage: {self.training_percentage})"
        elif self.split_strategy == SplitType.LOOCV:
            desc = "LOOCV"
        elif self.split_strategy == SplitType.STRATIFIED_K_FOLD:
            desc = f"stratified {self.split_count}-fold CV"
        elif self.split_strategy == SplitType.GROUP_K_FOLD:
            desc = f"{self.split_count}-fold CV over groups ({self.group_k_fold_config.describe_groups()})"
        return desc

    def is_with_test_set(self):
        return not(self.split_strategy.RANDOM and self.training_percentage == 1.)

    @staticmethod
    def get_documentation():
        doc = str(SplitConfig.__doc__)
        mapping = {
            "split_strategy (SplitType)": "split_strategy",
            "reports (ReportConfig)": "reports",
            "manual_config (:py:obj:`~immuneML.hyperparameter_optimization.config.ManualSplitConfig.ManualSplitConfig`)": "manual_config",
            "leave_one_out_config (:py:obj:`~immuneML.hyperparameter_optimization.config.LeaveOneOutConfig.LeaveOneOutConfig`)": "leave_one_out_config",
            "stratified_k_fold_config (:py:obj:`~immuneML.hyperparameter_optimization.config.StratifiedKFoldConfig.StratifiedKFoldConfig`)": "stratified_k_fold_config",
            "group_k_fold_config (:py:obj:`~immuneML.hyperparameter_optimization.config.GroupKFoldConfig.GroupKFoldConfig`)": "group_k_fold_config"
        }
        doc = update_docs_per_mapping(doc, mapping)
        return doc
