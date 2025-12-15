from src.pipeline import run_pipeline
from src.analysis import perform_raw_data_analysis
from src.visualization import visualize


def main():
    # perform_raw_data_analysis()

    print(f"Running pipeline...")

    run_pipeline()

    print(f"Finished running pipeline.")

    # visualize()


if __name__ == "__main__":
    main()
