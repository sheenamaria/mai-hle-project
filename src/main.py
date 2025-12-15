from src.config import experiments
from src.pipeline import run_pipeline
from src.analysis import perform_raw_data_analysis


def main():
    perform_raw_data_analysis()
    for exp_id, experiment in experiments.items():
        print(f"Running experiment {exp_id}...")

        run_pipeline(experiment)

        print(f"Finished running experiment {exp_id}.")


if __name__ == "__main__":
    main()
