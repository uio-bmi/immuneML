import os
import shutil
from unittest import TestCase

import pandas as pd

from immuneML.data_model.datasets.RepertoireDataset import RepertoireDataset
from immuneML.environment.EnvironmentSettings import EnvironmentSettings
from immuneML.environment.LabelConfiguration import LabelConfiguration
from immuneML.reports.data_reports.LabelOverlap import LabelOverlap
from immuneML.util.PathBuilder import PathBuilder


class TestLabelOverlap(TestCase):

    def setUp(self) -> None:
        os.environ["cache_type"] = "test"
        self.path = PathBuilder.remove_old_and_build(f'{EnvironmentSettings.tmp_test_path}/label_overlap/')
        self.create_dummy_dataset()

    def create_dummy_dataset(self):
        # Create a dataset with dummy labels
        labels = {
            "subject_id": ["s1", "s1", "s2", "s2", "s3"],
            "disease": ["healthy", "healthy", "sick", "sick", "healthy"],
            "age_group": ["young", "young", "old", "old", "young"]
        }

        label_config = LabelConfiguration()
        label_config.add_label("subject_id", values=["s1", "s2", "s3"])
        label_config.add_label("disease", values=["healthy", "sick"])
        label_config.add_label("age_group", values=["young", "old"])

        metadata_filepath = self.path / "metadata.csv"
        pd.DataFrame(labels).to_csv(metadata_filepath, index=False)

        self.dataset = RepertoireDataset(labels=labels, metadata_file=metadata_filepath)
        self.dataset.metadata_file = metadata_filepath

    def test_generate(self):
        # Test report generation with valid labels
        report = LabelOverlap(dataset=self.dataset,
                              result_path=self.path / "results/",
                              name="label_overlap_report",
                              column_label="disease",
                              row_label="age_group")

        # Check prerequisites
        self.assertTrue(report.check_prerequisites())

        # Generate report
        result = report._generate()

        # Check if files were created
        self.assertTrue(os.path.isfile(self.path / "results/label_overlap.csv"))
        self.assertTrue(os.path.isfile(self.path / "results/label_overlap.html"))

        # Check CSV content
        df = pd.read_csv(self.path / "results/label_overlap.csv", index_col=0)
        self.assertEqual(df.shape, (2, 2))  # 2x2 matrix for age_group vs disease
        self.assertEqual(df.loc["young", "healthy"], 3)  # 3 young healthy subjects
        self.assertEqual(df.loc["old", "sick"], 2)  # 2 old sick subjects

        # Check report result
        self.assertEqual(len(result.output_figures), 1)
        self.assertEqual(len(result.output_tables), 1)
        self.assertIsNotNone(result.info)

    def test_gene_label(self):
        # v_call is not a prediction target and is left out of get_label_names by default, but this report
        # asks for it explicitly, so epitope-against-germline heatmaps are not skipped
        labels = {**{key: list(values) for key, values in self.dataset.labels.items()},
                  "v_call": ["TRBV1", "TRBV1", "TRBV2", "TRBV2", "TRBV2"]}
        metadata_filepath = self.path / "metadata_with_genes.csv"
        pd.DataFrame(labels).to_csv(metadata_filepath, index=False)
        dataset = RepertoireDataset(labels=labels, metadata_file=metadata_filepath)

        self.assertNotIn("v_call", dataset.get_label_names())
        self.assertIn("v_call", dataset.get_label_names(include_gene_labels=True))

        report = LabelOverlap(dataset=dataset, result_path=self.path / "gene_results/",
                              name="label_overlap_report", column_label="v_call", row_label="disease")

        self.assertTrue(report.check_prerequisites())
        report._generate()

        df = pd.read_csv(self.path / "gene_results/label_overlap.csv", index_col=0)
        self.assertEqual(df.loc["healthy", "TRBV1"], 2)
        self.assertEqual(df.loc["sick", "TRBV2"], 2)

    def test_top_values_and_normalize(self):
        report = LabelOverlap.build_object(column_label="disease", row_label="subject_id", max_row_values=2,
                                           max_column_values=None, normalize="row", delimiter=None,
                                           name="label_overlap_report")
        report.dataset = self.dataset
        report.result_path = self.path / "top_results/"

        result = report._generate()

        # the CSV keeps all values, only the plot merges the least frequent ones into 'other'
        df = pd.read_csv(self.path / "top_results/label_overlap.csv", index_col=0)
        self.assertEqual(df.shape, (3, 2))

        fractions = pd.read_csv(self.path / "top_results/label_overlap_row_fractions.csv", index_col=0)
        self.assertEqual(fractions.loc["s1", "healthy"], 1.)
        self.assertEqual(fractions.loc["s2", "sick"], 1.)
        self.assertEqual(len(result.output_tables), 2)

        counts, row_totals, row_count = report._keep_top_rows(df, df.sum(axis=1))
        self.assertEqual(list(counts.index), ["s1", "s2", "other (1 values)"])
        self.assertEqual(counts.loc["other (1 values)", "healthy"], 1)
        self.assertEqual(row_count, 2)

        # healthy peaks in s1 (first row), sick in s2 (second row), so the columns follow the rows
        counts = report._keep_top_columns(counts, row_count)
        self.assertEqual(list(counts.columns), ["healthy", "sick"])

    def test_delimiter(self):
        labels = {"epitope": ["e1", "e1", "e2", "e2", "e2"],
                  "study_id": ["ref_2", "ref_1;ref_2", "ref_1", "ref_1", "ref_1;ref_1"]}
        metadata_filepath = self.path / "metadata_with_studies.csv"
        pd.DataFrame(labels).to_csv(metadata_filepath, index=False)
        dataset = RepertoireDataset(labels=labels, metadata_file=metadata_filepath)

        report = LabelOverlap(dataset=dataset, result_path=self.path / "delimiter_results/", name="label_overlap_report",
                              column_label="study_id", row_label="epitope", normalize="row", delimiter=";")
        report._generate()

        # combined values are split, and a repeated value in one example is counted once
        df = pd.read_csv(self.path / "delimiter_results/label_overlap.csv", index_col=0)
        self.assertEqual(sorted(df.columns), ["ref_1", "ref_2"])
        self.assertEqual(df.loc["e1", "ref_2"], 2)
        self.assertEqual(df.loc["e1", "ref_1"], 1)
        self.assertEqual(df.loc["e2", "ref_1"], 3)

        # fractions are per example, so the e1 row adds up to more than 1
        fractions = pd.read_csv(self.path / "delimiter_results/label_overlap_row_fractions.csv", index_col=0)
        self.assertEqual(fractions.loc["e1", "ref_2"], 1.)
        self.assertEqual(fractions.loc["e1", "ref_1"], 0.5)

    def test_boolean_label(self):
        # boolean label values must not be read by pandas as a mask when selecting columns
        labels = {"gbm": [True, True, False, False, False],
                  "age_group": ["young", "old", "old", "young", "middle"]}
        metadata_filepath = self.path / "metadata_with_boolean.csv"
        pd.DataFrame(labels).to_csv(metadata_filepath, index=False)
        dataset = RepertoireDataset(labels=labels, metadata_file=metadata_filepath)

        report = LabelOverlap(dataset=dataset, result_path=self.path / "boolean_results/", name="label_overlap_report",
                              column_label="gbm", row_label="age_group", normalize="row")
        report._generate()

        df = pd.read_csv(self.path / "boolean_results/label_overlap.csv", index_col=0)
        self.assertEqual(df.loc["old", "True"], 1)
        self.assertEqual(df.loc["old", "False"], 1)
        self.assertEqual(df.loc["middle", "False"], 1)

    def test_invalid_labels(self):
        # Test with invalid label names
        report = LabelOverlap(dataset=self.dataset,
                              result_path=self.path / "results/",
                              name="label_overlap_report",
                              column_label="invalid_label",
                              row_label="disease")

        self.assertFalse(report.check_prerequisites())

    def tearDown(self) -> None:
        shutil.rmtree(self.path.parent, ignore_errors=True)
