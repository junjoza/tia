import logging
from pathlib import Path
from typing import Dict, Optional, Tuple, TypeAlias

import pandas as pd
from comet import download_model, load_from_checkpoint

Tier: TypeAlias = Tuple[float, float]


class CometQE:
    """
    A class to calculate COMET-QE scores for translation evaluation
    """

    def __init__(
        self,
        csv_file: str,
        src: str,
        mt: str,
        model_name: str = "Unbabel/wmt22-cometkiwi-da",
        batch_size: int = 8,
        quality_tiers: Optional[Dict[str, Tier]] = None,
        log_level: Optional[str] = None,
        log_file: Optional[Path] = None,
    ):
        """
        Initalize the COMET-QE evaluator.

        Args:
            csv_file: path to the CSV file
            src: Name of the source text column
            mt: Name of the machine translation column
            mode: COMET model name to use
            batch_size: Batch size for prediction
            quality_tiers: Custom quality tiers with score rangers
            log_level: Logging Level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
            log_file: Path to log file (optional)
        """

        self.csv_file = Path(csv_file)
        self.src = src
        self.mt = mt
        self.model_name = model_name
        self.batch_size = batch_size
        self.df: Optional[pd.DataFrame] = None
        self.scores = None
        self.model = None
        self.results = {}

        # Default quality tiers:
        self.quality_tiers = quality_tiers or {
            "excellent": (0.8, 1.0),
            "good": (0.6, 0.8),
            "fair": (0.4, 0.6),
            "poor": (0.0, 0.4),
        }

        # Setup Logging
        self.logger = logging.getLogger(__name__)

    def __call__(self) -> pd.DataFrame:
        """
        Calculate COMET-QE scores when teh instance is called.

        Returns:
            DataFrame with original data and COMET-QE scores.
        """
        return self.compute_scores()

    def compute_scores(self):
        """
        Calculate COMET-QE scores for the translation pairs.

        Returns:
            DataFrame with original and COMET-QE scores
        """

        try:
            # Validate input files exists
            if not self.csv_file.exists():
                raise FileNotFoundError(f"CSV not found: {self.csv_file}")

            # Load the CSV file
            self.logger.info(f"Loading CSV file: {self.csv_file}")
            self.df = pd.read_csv(self.csv_file)

            # Validate columns
            self.__validate_columns()

            # Handle missing values
            self.__handle_missing_values()

            # Load the COMET-QE model
            self.__load_model()

            # Calculate scores()
            self.__calculate_scores()

            # Calculate stats
            self.__calculate_stats()

            self.logger.info("COMET-QE score calculation completed successfully")
            return self.df
        except Exception as e:
            self.logger.error(f"Error calculating COMET-QE scores: {str(e)}")
            raise

    def __validate_columns(self):
        """
        Validate that requried columns exist in the DataFrame
        """
        for col, title in zip([self.src, self.mt], ["Source", "Translation"]):
            if col not in self.df.columns:
                raise ValueError(
                    f"{title} column '{col}' not found in CSV file."
                    f"Available columns: {list(self.df.columns)}"
                )

    def __handle_missing_values(self):
        """
        Handle missing values in the source and MT columns
        """

        original_count = len(self.df)
        self.df = self.df.dropna(subset=[self.src, self.mt])
        new_count = len(self.df)

        if original_count != new_count:
            self.logger.warning(
                f"Removed {original_count - new_count} rows with missing values"
                f"Remaining rows: {new_count}"
            )
        else:
            self.logger.info("No data were dropped")

    def __load_model(self):
        """
        Download and load the COMET-QE model.
        """
        self.logger.info(f"Loading COMET-QE model: {self.model_name}")
        model_path = download_model(self.model_name)
        self.model = load_from_checkpoint(model_path)

    def __calculate_scores(self):
        """
        Calculate COMET-QE scores for all translation pairs.
        """

        sources = self.df[self.src].astype(str).tolist()
        translations = self.df[self.mt].astype(str).tolist()

        self.logger.info(
            f"Calculating COMET-QE scores for {len(sources)} translation pairs..."
        )

        data = [{"src": src, "mt": mt} for src, mt in zip(sources, translations)]
        scores = self.model.predict(data, batch_size=self.batch_size, gpus=1)

        self.df["comet_qe"] = scores.scores
        self.scores = scores.scores

    def __calculate_stats(self):
        """
        Calculate statistics and quality distributions
        """

        # Basic statistics
        self.results["mean_score"] = self.df["comet_qe"].mean()
        self.results["std_score"] = self.df["comet_qe"].std()
        self.results["min_score"] = self.df["comet_qe"].min()
        self.results["max_score"] = self.df["comet_qe"].max()
        self.results["count"] = len(self.df)

        # Quality distribution & Overall
        mean_score = self.results["mean_score"]
        self.results["quality_distribution"] = {}
        for quality, (min_range, max_range) in self.quality_tiers.items():
            count = len(
                self.df[
                    (self.df["comet_qe"] > min_range)
                    & (self.df["comet_qe"] <= max_range)
                ]
            )

            percentage = (count / len(self.df)) * 100
            self.results["quality_distribution"][quality] = {
                "count": count,
                "percentage": percentage,
            }

            if mean_score > min_range and mean_score <= max_range:
                self.results["overall_quality"] = quality

    def show_stats(self):
        """
        Display comprehensive statistics.
        """

        if not self.results:
            self.logger.warning("No results available. Call compute_scores() first.")
            return

        stats_lines = [
            "=" * 60,
            "COMET-QE EVALUATION RESULTS",
            "=" * 60,
            f"Source column: {self.src}",
            f"MT column: {self.mt}",
            f"Number of translations evaluated: {self.results['count']}",
            f"Mean COMET-QE score: {self.results['mean_score']:.4f}",
            f"Standard deviation: {self.results['std_score']:.4f}",
            f"Minimum score: {self.results['min_score']:.4f}",
            f"Maximum score: {self.results['max_score']:.4f}",
            "=" * 60,
            f"OVERALL QUALITY: {self.results['overall_quality']}",
            "",
            "QUALITY DISTRIBUTION:",
        ]

        for (quality, stats), (min_range, max_range) in zip(self.results["quality_distribution"].items(), self.quality_tiers.values()):
            stats_lines.append(
                f"{quality.capitalize():<10} ({max_range:.2f} - {min_range:.2f}): {stats['count']:>4} translations "
                f"({stats['percentage']:5.1f}%)"
            )

        # Print to console
        print("\n".join(stats_lines))

        # Also log the statistics
        self.logger.info("COMET-QE evaluation results:")
        for line in stats_lines:
            if not line.startswith("=") and line.strip():
                self.logger.info(line.strip())

    def resume(self):
        """
        Display a brief summary of the results.
        """
        if not self.results:
            self.logger.warning("No results available. Call compute_scores() first.")
            return

        resume_lines = [
            "COMET-QE SUMMARY",
            "-" * 40,
            f"Mean Score: {self.results['mean_score']:.4f}",
            f"Overall Quality: {self.results['overall_quality']}",
            f"Translations: {self.results['count']}",
        ]

        print("\n".join(resume_lines))
        for line in resume_lines:
            if not line.startswith("-"):
                self.logger.info(line)
